// SPDX-License-Identifier: GPL-3.0-or-later
//! Robustness tests for [`spyres_next_star::init_initial_model`] covering
//! `make_brown_dwarf` (default, `Pc* x 1e2`, and `Pc* x 1e-2`) and
//! `make_planets` stage 1 with their actual MESA `inlist` compositions and
//! `lowT_Freedman11` opacity settings.

use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, ONE_THIRD};
use spyres_eos::I_LN_PGAS;
use spyres_kap::{KapConfig, KapLowTOption};
use spyres_math::{exp, log10};
use spyres_next_eos::FastEos;
use spyres_next_star::init_initial_model::{
    build_initial_model_with_stats, InitialModelSpec,
};
use spyres_next_star::init_mod::LoadedModel;
use spyres_next_star::species::Species;

fn kap_freedman11(zbase: f64) -> KapConfig {
    KapConfig {
        zbase,
        kap_low_t_option: KapLowTOption::LowTFreedman11,
        ..KapConfig::default()
    }
}

fn converged_center_log10_p(
    model: &LoadedModel,
    spec: &InitialModelSpec,
) -> f64 {
    let sp = Species::of_net_name(&spec.net_name).expect("load network");
    let catalog = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = sp
        .names()
        .iter()
        .map(|name| {
            catalog
                .get_by_name(name)
                .expect("known isotope in catalog")
                .chem_id
        })
        .collect();
    let k = model.state.ln_rho.len() - 1;
    let xa: Vec<f64> = (0..chem_id.len())
        .map(|s| model.state.x.species(s)[k])
        .collect();
    let ln_rho = model.state.ln_rho[k];
    let ln_t = model.state.ln_t[k];
    let eos = FastEos::with_config(chem_id, spec.eos_cfg.clone())
        .expect("FastEos::with_config");
    let z = eos.eval_zone(ln_rho, ln_t, &xa, 0).expect("eval_zone");
    let p_tot = exp(z.res[I_LN_PGAS]) + (ONE_THIRD * CRAD) * exp(4.0 * ln_t);
    log10(p_tot)
}

fn check_case(name: &str, spec: &InitialModelSpec, max_shoots: Option<u64>) {
    let sp = Species::of_net_name(&spec.net_name).expect("load network");
    let t0 = std::time::Instant::now();
    let built = build_initial_model_with_stats(&sp, spec)
        .unwrap_or_else(|e| panic!("{name}: build failed: {e}"));
    let wall_s = t0.elapsed().as_secs_f64();
    let mass: f64 = built.model.state.dm.iter().sum();
    let radius = built.model.state.ln_r[0].exp();
    let err_m = (mass - spec.mass_g) / spec.mass_g;
    let err_r = (radius - spec.radius_cm) / spec.radius_cm;
    let log10_pc_star = converged_center_log10_p(&built.model, spec);
    println!(
        "INITIAL_MODEL_ROBUST {name}: start_log10_p={:.4} \
         log10_pc_star={log10_pc_star:.4} shoots={} evals={} err_m={err_m:.3e} \
         err_r={err_r:.3e} wall_s={wall_s:.3}",
        spec.center_log_p_1st_try, built.shoots, built.eos_evals
    );
    assert!(
        err_m.abs() < 1.0e-4,
        "{name}: |err_m| = {:.3e} >= 1e-4",
        err_m.abs()
    );
    assert!(
        err_r.abs() < 1.0e-4,
        "{name}: |err_r| = {:.3e} >= 1e-4",
        err_r.abs()
    );
    if let Some(limit) = max_shoots {
        assert!(
            built.shoots <= limit,
            "{name}: shoots {} > {limit}",
            built.shoots
        );
    }
}

fn brown_dwarf_spec(center_log_p_1st_try: f64) -> InitialModelSpec {
    InitialModelSpec {
        center_log_p_1st_try,
        kap_cfg: kap_freedman11(0.0001),
        ..InitialModelSpec::new(1.9892e31, 3.5e10, 0.0001)
    }
}

fn brown_dwarf_pc_star_log10() -> f64 {
    let default_spec = brown_dwarf_spec(10.9);
    let sp =
        Species::of_net_name(&default_spec.net_name).expect("load network");
    let built = build_initial_model_with_stats(&sp, &default_spec)
        .expect("default make_brown_dwarf build");
    converged_center_log10_p(&built.model, &default_spec)
}

#[test]
fn make_brown_dwarf_default_converges_fast() {
    let spec = brown_dwarf_spec(10.9);
    check_case("make_brown_dwarf_default", &spec, Some(15));
}

#[test]
fn make_brown_dwarf_pc_1e2_above_answer_converges() {
    let log10_pc_star = brown_dwarf_pc_star_log10();
    let spec = brown_dwarf_spec(log10_pc_star + 2.0);
    check_case("make_brown_dwarf_pc_star_1e2", &spec, None);
}

#[test]
fn make_brown_dwarf_pc_1em2_below_answer_converges() {
    let log10_pc_star = brown_dwarf_pc_star_log10();
    let spec = brown_dwarf_spec(log10_pc_star - 2.0);
    check_case("make_brown_dwarf_pc_star_1em2", &spec, None);
}

#[test]
fn make_planets_stage1_converges() {
    let planets = InitialModelSpec {
        initial_y: 0.24,
        kap_cfg: kap_freedman11(0.02),
        ..InitialModelSpec::new(1.8389e30, 1.39822e10, 0.02)
    };
    check_case("make_planets_stage1", &planets, Some(15));
}
