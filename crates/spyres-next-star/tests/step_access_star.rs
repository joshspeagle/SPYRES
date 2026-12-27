// SPDX-License-Identifier: GPL-3.0-or-later
//! Two-star capture loaders and real-star step-access bit-equality tests.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_next_engine::engine::{
    Acceptance, Prepared, StepPlan, TryResult, TryVerdict,
};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::conv_speed::MLT_VC;
use spyres_next_star::mlt::MltOption;
use spyres_next_star::recipe::Guess;
use spyres_next_star::run::{
    load_speeds, load_speeds_star, load_start, load_start_for, load_start_star,
    load_start_star_for, Micro,
};
use spyres_next_star::species::Species;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

const STEPDUMP: &str = "\
# first_model: 3
# steps_per_star: 1
# expected_stars: 2
# occurrence: 1
# stage: 1
RUN
NAMES 1 7 5 2 2 lnd lnT lnR L v h1 he4
EQNAMES 1 7 dlnd_dt dlnE_dt dlnR_dt equL dv_dt equ_h1 equ_he4
CALL 1 3 40B3880000000000 3FB999999999999A 3FC999999999999A 1 1
STATE 1 3 1 3FF0000000000000 4024000000000000 4034000000000000 403E000000000000 4010000000000000 3FE6666666666666 3FD3333333333333
DM 1 3 1 46293E5939A08CEA
AUX 1 3 1 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 405EE00000000000 0000000000000000 0000000000000000 0000000000000000
EQU 1 3 1 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000
STATE 1 3 2 3FF8000000000000 4025000000000000 4033800000000000 403D000000000000 4008000000000000 3FE3333333333333 3FD999999999999A
DM 1 3 2 46393E5939A08CEA
AUX 1 3 2 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 407C840000000000 0000000000000000 0000000000000000 0000000000000000
EQU 1 3 2 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000
NAMES 2 7 5 2 2 lnd lnT lnR L v h1 he4
EQNAMES 2 7 dlnd_dt dlnE_dt dlnR_dt equL dv_dt equ_h1 equ_he4
CALL 2 3 40B3880000000000 3FB999999999999A 3FC999999999999A 1 1
STATE 2 3 1 4000000000000000 4026000000000000 4035000000000000 403F000000000000 4014000000000000 3FE0000000000000 3FE0000000000000
DM 2 3 1 4642EEC2EB3869AF
AUX 2 3 1 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 4088AE0000000000 0000000000000000 0000000000000000 0000000000000000
EQU 2 3 1 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000
STATE 2 3 2 4004000000000000 4027000000000000 4034800000000000 403E000000000000 4018000000000000 3FD999999999999A 3FE3333333333333
DM 2 3 2 46493E5939A08CEA
AUX 2 3 2 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 408F9C0000000000 0000000000000000 0000000000000000 0000000000000000
EQU 2 3 2 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000
";

const MANIFEST: &str = r#"
schema = "spyres-capture/1"
writer = "synthetic-test"
created_at = "2026-12-25T00:00:00.000000Z"

[engine]
name = "synthetic"
version = "0.2.0"
version_line = "0.2.0"
commit = ""
command = ["synthetic"]
numerics_mode = "strict"

[case]
suite = "binary"
case = "pair_fixture"
target = "synthetic"
part = 1
part_inlist = "inlist_pair"
skip_optional = true
op_split_burn = false
rotation = false

[request]
window = "m3-3"
first_model = 3
last_model = 3
keep = []
occurrence = 1
every_call = false
jacobian_zones = "1:100"
jacobian_iterations = 0
artifacts = []
status = "ready"
raw_stepdump_sha256 = "8f575be6368e244058c0f6ccedc5c3e56276471a476d23204613bf1f30b18cf9"
raw_stepdump_bytes = 2282
missing_models = []
incomplete_models = []
missing_artifacts = []

[conventions]
zone_order = "surface-first"
frozen_zone_index = "1-based, zone 1 at the surface"
new_zone_index = "k = frozen zone - 1 (no reversal)"
float_encoding = "IEEE-754 binary64 as 16 upper-case hex digits"
variable_order = "frozen solver slot order (layout.variables)"
jacobian_storage = "frozen row-major blocks"
jacobian_scaling = "partial derivative times x_scale"
lower_block = "d equ(k) / d x(k-1)"
upper_block = "d equ(k) / d x(k+1)"
row_pairing = "equation slot i is paired with variable slot i"
start_state = "solver state at the call"

[layout]
nvar = 7
nvar_hydro = 5
species = 2
variables = ["lnd", "lnT", "lnR", "L", "v", "h1", "he4"]
equations = ["dlnd_dt", "dlnE_dt", "dlnR_dt", "equL", "dv_dt", "equ_h1", "equ_he4"]
species_names = ["h1", "he4"]
aux_columns = [
  "Peos",
  "opacity",
  "gradT",
  "gradr",
  "grada",
  "eps_nuc",
  "mlt_vc",
  "chiRho",
  "chiT",
  "Cp",
]

[dump]
runs = 1
done = true
header = [
  "first_model: 3",
  "steps_per_star: 1",
  "expected_stars: 2",
  "occurrence: 1",
  "stage: 1",
]
models = [3]

[[files]]
path = "stepdump.txt"
role = "stepdump"
facility = "stepdump"
sha256 = "8f575be6368e244058c0f6ccedc5c3e56276471a476d23204613bf1f30b18cf9"
bytes = 2282

[[snapshots]]
star = 1
model = 3
call = 1
nz = 2
dt_s = 5000.0
age_start_s = 1000.0
age_source = "synthetic"
quantities = ["start_state", "aux_outputs", "age"]
jacobian_iterations = []
file = "stepdump.txt"

[[snapshots]]
star = 2
model = 3
call = 1
nz = 2
dt_s = 5000.0
age_start_s = 2000.0
age_source = "synthetic"
quantities = ["start_state", "aux_outputs", "age"]
jacobian_iterations = []
file = "stepdump.txt"
"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres-step-access-star-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bits(s: &State) -> Vec<u64> {
    let n = s.x.n_species();
    let mut out = Vec::new();
    for v in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        out.extend(v.iter().map(|x| x.to_bits()));
    }
    for sp in 0..n {
        out.extend(s.x.species(sp).iter().map(|x| x.to_bits()));
    }
    out.push(s.age.to_bits());
    out.push(s.dt.to_bits());
    out.push(s.model_number);
    for f in &s.fields {
        out.extend(f.values.iter().map(|x| x.to_bits()));
    }
    out
}

fn star_engine(dt_yr: f64, with_tdc: bool) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    assert_eq!(cfg.guess, Guess::PredictOneIteration);
    if with_tdc {
        cfg.conv.option = MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha));
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * YEAR;
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    e
}

fn ready(p: Prepared) -> StepPlan {
    match p {
        Prepared::Ready(plan) => plan,
        Prepared::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn finished(r: TryResult) -> Vec<spyres_next_engine::budget::EstimatorTerm> {
    match r {
        TryResult::Finished(terms) => terms,
        TryResult::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

fn accepted(v: TryVerdict) -> Acceptance {
    match v {
        TryVerdict::Accept(a) => a,
        TryVerdict::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

#[test]
fn load_start_star_and_speeds_star_read_both_stars_and_match_default() {
    let dir = TempDir::new();
    fs::write(dir.0.join("stepdump.txt"), STEPDUMP).expect("write stepdump");
    fs::write(dir.0.join("manifest.toml"), MANIFEST).expect("write manifest");

    let sp = Species::new(
        vec!["h1".to_owned(), "he4".to_owned()],
        vec![1.0, 4.0],
        vec![1.0, 2.0],
    )
    .expect("species");
    let wrong_sp = Species::new(
        vec!["he4".to_owned(), "h1".to_owned()],
        vec![4.0, 1.0],
        vec![2.0, 1.0],
    )
    .expect("wrong species");

    let s1_def = load_start(&dir.0, 3).expect("load_start");
    let s1 = load_start_star(&dir.0, 1, 3).expect("load_start_star 1");
    let s1_for = load_start_for(&dir.0, 3, &sp).expect("load_start_for");
    let s1_star_for =
        load_start_star_for(&dir.0, 1, 3, &sp).expect("load_start_star_for 1");
    assert_eq!(bits(&s1), bits(&s1_def));
    assert_eq!(bits(&s1_for), bits(&s1_def));
    assert_eq!(bits(&s1_star_for), bits(&s1_def));
    assert_eq!(s1.ln_rho, [1.0, 1.5]);
    assert_eq!(s1.age, 1000.0);

    let s2 = load_start_star(&dir.0, 2, 3).expect("load_start_star 2");
    let s2_for =
        load_start_star_for(&dir.0, 2, 3, &sp).expect("load_start_star_for 2");
    assert_eq!(bits(&s2), bits(&s2_for));
    assert_eq!(s2.ln_rho, [2.0, 2.5]);
    assert_eq!(s2.age, 2000.0);

    let v1_def = load_speeds(&dir.0, 3).expect("load_speeds");
    let v1 = load_speeds_star(&dir.0, 1, 3).expect("load_speeds_star 1");
    let v2 = load_speeds_star(&dir.0, 2, 3).expect("load_speeds_star 2");
    assert_eq!(v1, v1_def);
    assert_eq!(v1, [123.5, 456.25]);
    assert_eq!(v2, [789.75, 1011.5]);

    assert!(load_start_star_for(&dir.0, 2, 3, &wrong_sp).is_err());
    assert!(load_start_star(&dir.0, 3, 3).is_err());
    assert!(load_speeds_star(&dir.0, 3, 3).is_err());
}

#[test]
fn star_recipe_redo_is_bit_identical_with_prediction_and_finish_try() {
    let mut e_ref = star_engine(5e5, true);
    let mut e_redo = star_engine(5e5, true);

    // Advance one step so predictor history and convective speeds exist.
    assert!(matches!(
        e_ref.step().unwrap(),
        StepOutcome::Accepted { .. }
    ));
    assert!(matches!(
        e_redo.step().unwrap(),
        StepOutcome::Accepted { .. }
    ));
    assert!(e_ref.state().field(MLT_VC).is_some());
    assert!(e_redo.state().field(MLT_VC).is_some());

    // Reference: single try -> assess -> commit.
    let mut p_ref = ready(e_ref.prepare_step().unwrap());
    let t_ref = finished(e_ref.try_step(&mut p_ref).unwrap());
    let a_ref = accepted(e_ref.assess_try(&mut p_ref, &t_ref).unwrap());
    let ref_next_dt = a_ref.next_dt();
    e_ref.commit(p_ref, a_ref).unwrap();

    // Redo without enable_redo fails without touching counters.
    let mut e_unopt = star_engine(5e5, true);
    let mut p_unopt = ready(e_unopt.prepare_step().unwrap());
    assert!(!p_unopt.redo_enabled());
    let _ = finished(e_unopt.try_step(&mut p_unopt).unwrap());
    assert!(matches!(
        e_unopt.redo(&mut p_unopt, 2),
        Err(spyres_next_engine::EngineError::Component { .. })
    ));
    assert_eq!(e_unopt.redos(), 0);
    assert_eq!(p_unopt.redos(), 0);
    assert_eq!(e_unopt.wasted_work().tries, 0);

    // Redo path: enable_redo -> try -> redo -> try -> assess -> commit.
    let mut p_redo = ready(e_redo.prepare_step().unwrap());
    assert!(!p_redo.redo_enabled());
    e_redo.enable_redo(&mut p_redo).unwrap();
    assert!(p_redo.redo_enabled());
    let dt_plan = p_redo.dt();
    let _ = finished(e_redo.try_step(&mut p_redo).unwrap());
    e_redo.redo(&mut p_redo, 2).unwrap();
    assert_eq!(p_redo.redos(), 1);
    assert_eq!(e_redo.redos(), 1);
    assert_eq!(p_redo.tries(), 0);
    assert_eq!(p_redo.retried(), 0);
    assert_eq!(e_redo.retries().total(), 0);
    assert_eq!(p_redo.dt().to_bits(), dt_plan.to_bits());
    assert_eq!(e_redo.wasted_work().tries, 1);

    let t_redo = finished(e_redo.try_step(&mut p_redo).unwrap());
    let a_redo = accepted(e_redo.assess_try(&mut p_redo, &t_redo).unwrap());
    assert_eq!(a_redo.next_dt().to_bits(), ref_next_dt.to_bits());
    e_redo.commit(p_redo, a_redo).unwrap();

    assert_eq!(bits(e_redo.state()), bits(e_ref.state()));
}

#[test]
fn a_repeated_try_after_an_assessed_try_leaves_no_trace_in_the_next_steps() {
    // MESA's redo (`evolve.f90:2148-2173`): the abandoned try was assessed
    // (stall history, step limits judged), and three steps later the state
    // is still the bits of a run that never tried it.
    let mut e_ref = star_engine(5e5, true);
    let mut e_rep = star_engine(5e5, true);
    for e in [&mut e_ref, &mut e_rep] {
        assert!(matches!(e.step().unwrap(), StepOutcome::Accepted { .. }));
    }
    let mut p = ready(e_rep.prepare_step().unwrap());
    let unopt = e_rep.repeat_try(&mut p, 2);
    assert!(matches!(
        unopt,
        Err(spyres_next_engine::EngineError::Component { .. })
    ));
    e_rep.enable_redo(&mut p).unwrap();
    let dt_plan = p.dt();
    let t = finished(e_rep.try_step(&mut p).unwrap());
    let _ = accepted(e_rep.assess_try(&mut p, &t).unwrap());
    e_rep.repeat_try(&mut p, 2).unwrap();
    assert_eq!(p.redos(), 1);
    assert_eq!(p.tries(), 0);
    assert_eq!(p.retried(), 0);
    assert_eq!(e_rep.retries().total(), 0);
    assert_eq!(p.dt().to_bits(), dt_plan.to_bits());
    assert_eq!(e_rep.redone_work().tries, 1);
    let t = finished(e_rep.try_step(&mut p).unwrap());
    let a = accepted(e_rep.assess_try(&mut p, &t).unwrap());
    e_rep.commit(p, a).unwrap();
    assert!(matches!(
        e_ref.step().unwrap(),
        StepOutcome::Accepted { .. }
    ));
    for _ in 0..3 {
        for e in [&mut e_ref, &mut e_rep] {
            assert!(matches!(e.step().unwrap(), StepOutcome::Accepted { .. }));
        }
    }
    assert_eq!(bits(e_rep.state()), bits(e_ref.state()));
    assert_eq!(e_rep.state().dt.to_bits(), e_ref.state().dt.to_bits());
}

#[test]
fn star_recipe_prepare_step_at_most_and_lower_plan_dt_are_bit_identical() {
    let cap = 2.5e5 * YEAR;
    let mut e_direct = star_engine(2.5e5, true);
    let mut e_at_most = star_engine(5e5, true);
    let mut e_lowered = star_engine(5e5, true);

    let mut p_direct = ready(e_direct.prepare_step().unwrap());
    let t_direct = finished(e_direct.try_step(&mut p_direct).unwrap());
    let a_direct =
        accepted(e_direct.assess_try(&mut p_direct, &t_direct).unwrap());
    e_direct.commit(p_direct, a_direct).unwrap();

    let mut p_at_most = ready(e_at_most.prepare_step_at_most(cap).unwrap());
    assert_eq!(p_at_most.dt().to_bits(), cap.to_bits());
    let t_at_most = finished(e_at_most.try_step(&mut p_at_most).unwrap());
    let a_at_most =
        accepted(e_at_most.assess_try(&mut p_at_most, &t_at_most).unwrap());
    e_at_most.commit(p_at_most, a_at_most).unwrap();

    let mut p_lowered = ready(e_lowered.prepare_step().unwrap());
    e_lowered.lower_plan_dt(&mut p_lowered, cap).unwrap();
    assert_eq!(p_lowered.dt().to_bits(), cap.to_bits());
    let t_lowered = finished(e_lowered.try_step(&mut p_lowered).unwrap());
    let a_lowered =
        accepted(e_lowered.assess_try(&mut p_lowered, &t_lowered).unwrap());
    e_lowered.commit(p_lowered, a_lowered).unwrap();

    assert_eq!(bits(e_at_most.state()), bits(e_direct.state()));
    assert_eq!(bits(e_lowered.state()), bits(e_direct.state()));
}
