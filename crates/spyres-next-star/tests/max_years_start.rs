//! The first step obeys `max_years_for_timestep` (`#2225`).

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::evolve;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// MESA clips the loaded model's next step to `max_years_for_timestep`
/// (`init.f90:1052-1053`): a start whose step is ten times the cap takes
/// its first step at most at the cap.
#[test]
fn the_first_step_of_a_run_is_at_most_max_years_for_timestep() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = false;
    let cap = 1e5;
    cfg.mesa_controls.max_years_for_timestep = cap;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 10.0 * cap * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, 1, |_, _, _| {}).expect("run");
    let first = out.steps.first().expect("one step");
    assert!(
        first.dt <= cap * YEAR,
        "first step {} yr above the cap {cap} yr",
        first.dt / YEAR
    );
}
