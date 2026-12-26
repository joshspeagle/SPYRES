// SPDX-License-Identifier: GPL-3.0-or-later
//! Short first steps on MESA's `timing` ZAMS model (`#2225`): the Newton
//! correction norm's luminosity weight has a floor set by the equation of
//! state's round-off summed into `L`
//! (`spyres_next_star::physics::LUM_NOISE_FRACTION`). Without it, a
//! first step of `1e-5` yr stalls because that noise grows as `1/dt`. With
//! it, a few steps from `1e-5` yr are taken with no rejected try.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::init_mod::{
    load_mod_file, read_mod_net_name, StartOverrides,
};
use spyres_next_star::run::evolve;
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;

#[test]
fn a_first_step_of_1e_minus_5_years_takes_five_steps_without_a_retry() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let p = inputs.join("star/test_suite/timing/standard_zams.mod");
    if !p.is_file() {
        let skip =
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        assert!(
            skip,
            "{} missing: fetch the test inputs, or set \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip",
            p.display()
        );
        println!("SKIPPED: {} missing", p.display());
        return;
    }
    let net = read_mod_net_name(&p).expect("network name");
    let sp = Species::of_net_name(&net).expect("species");
    let m = load_mod_file(&p, &sp, &StartOverrides::default()).expect("load");
    let cfg = StarConfig::new(&net, 0.02, 1.89);
    let mut s = m.state;
    s.dt = 1e-5 * YEAR;
    let mut retries = 0;
    let out = evolve::<Exact>(&cfg, s, 0.0, 5, |row, _, _| {
        retries += row.num_retries;
    })
    .expect("five short steps");
    assert_eq!(out.steps.len(), 5, "{}", out.stop);
    assert_eq!(retries, 0);
    assert_eq!(out.retries.solve, 0, "{:?}", out.retries);
}
