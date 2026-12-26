// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's relaxes after the pre-main-sequence build (`init.f90:1077-1110`,
//! `#2225`): `relax_num_steps` and `relax_to_radiative_core` on a built
//! 4 Msun star, whose centre heats as it contracts, and `relax_mass_scale`.

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::init_prems::{build_pre_ms_model, PreMsSpec};
use spyres_next_star::prems_relax::{
    relax_after_pre_ms, relax_after_pre_ms_observed, PreMsRelax,
};
use spyres_next_star::relax::relax;
use spyres_next_star::relax_ops::{
    lnuc_div_lphot, RadiativeCoreControls, RelaxMassScale,
};
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;

fn built(mass: f64) -> (StarConfig, spyres_next_engine::state::State, f64) {
    let sp = Species::of_net_name("basic.net").expect("species");
    let spec = PreMsSpec::new(mass, 0.02);
    let m = build_pre_ms_model(&sp, &spec).expect("pre-MS build");
    let cfg = StarConfig::new("basic.net", 0.02, spec.mixing_length_alpha);
    let dt = m.dt_next.expect("built dt_next");
    (cfg, m.state, dt)
}

fn t_center(s: &spyres_next_engine::state::State) -> f64 {
    Exact::exp(s.ln_t[s.n_zones() - 1])
}

/// The 4 Msun star (`make_zams`' mass) with the mesh on: `relax_num_steps`
/// takes its 300 models, then the radiative-core relax heats the centre as
/// the star contracts and ends on `conv_mx1_bot` (`relax.f90:3500-3530`):
/// the bottom of the largest convective region leaves the centre after the
/// smallest seen fell below `pre_ms_check_radiative_core_start`.
///
/// That control is `2e-5` here, not MESA's `1d-6`: the built star's
/// innermost cell holds `q_at_nz = 1d-5` of the mass
/// (`pre_ms_model.f90:397`), a fully convective core reads that as its
/// bottom, and this engine's remesh does not yet shrink the centre cell
/// toward `max_center_cell_dq` as MESA's does (`mesh_plan.f90:151`).
#[test]
fn the_pre_ms_relaxes_heat_the_centre_and_end_on_a_radiative_core() {
    let (mut cfg, s, dt) = built(4.0);
    // The mesh with MESA's limits on the outer and centre cells, and
    // MESA's `min_timestep_limit` (`1d-6` s).
    cfg.remesh = true;
    cfg.mesh_cell_limits = (Some(1e-12), Some(1e-7));
    cfg.min_dt_s = 1e-6;
    let t0 = t_center(&s);
    let mut core: Vec<(f64, f64, f64)> = Vec::new();
    let mut spec = PreMsRelax::mesa(4.0, dt);
    spec.radiative_core = Some(RadiativeCoreControls {
        start: 2e-5,
        ..RadiativeCoreControls::default()
    });
    let out =
        relax_after_pre_ms_observed::<Exact>(&cfg, s, &spec, &mut |name, v| {
            if name == "relax_to_radiative_core" {
                let bot = v.row.conv_mx.expect("conv_mx rows")[1];
                let r = lnuc_div_lphot(v).expect("Lnuc/L");
                core.push((t_center(v.state), bot, r));
            }
        })
        .expect("relaxes");
    assert_eq!(out.relaxes.len(), 2);
    assert_eq!(out.relaxes[0].steps, 300);
    let (t_end, last_bot, last_ratio) = *core.last().expect("a core model");
    let min_bot = core.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    assert!(
        min_bot < 2e-5 && last_bot > 1e-3 && last_ratio <= 0.1,
        "ended with conv_mx1_bot {last_bot:e} (smallest {min_bot:e}), \
         Lnuc/L {last_ratio:e}"
    );
    assert!(t_end > 2.0 * t0, "Tc {t_end:e} from {t0:e}");
    assert_eq!(out.final_state.dt, dt);
}

/// `relax_mass_scale` waits for the step to reach `0.9 *
/// change_mass_years_for_dt`, then moves `log10` mass by at most
/// `dlgm_per_step` per model, ending on the exact new mass with every
/// cell's mass scaled by the same factor.
#[test]
fn relax_mass_scale_moves_the_mass_in_log_steps_to_the_exact_new_mass() {
    let (cfg, s, _) = built(1.0);
    let m0: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    let new_mass = 1.0025;
    let mut op = RelaxMassScale::new(new_mass, 1e-3, 1.0);
    let (out, _) = relax::<Exact>(&cfg, s.clone(), &mut op).expect("relax");
    let m1: f64 =
        out.final_state.dm.iter().sum::<f64>() + out.final_state.inner.m;
    eprintln!(
        "MASS {} -> {} in {} models ({})",
        m0 / M_SUN,
        m1 / M_SUN,
        out.steps,
        out.stop
    );
    // Summing scaled cell masses: one rounding per cell and per addition.
    let n = f64::from(u32::try_from(out.final_state.n_zones()).expect("nz"));
    let bound = 2.0 * n * f64::EPSILON;
    assert!((m1 / (new_mass * M_SUN) - 1.0).abs() < bound, "{m1:e}");
    // log10(1.0025) = 1.08e-3: two scaling models, the second clipped at
    // new_mass, then the model that finds it there.
    assert!(out.steps >= 3, "{} models", out.steps);
    let f = out.final_state.dm[0] / s.dm[0];
    for k in 0..s.n_zones() {
        let fk = out.final_state.dm[k] / s.dm[k];
        assert!((fk / f - 1.0).abs() < 8.0 * f64::EPSILON, "cell {k}");
    }
}

/// MESA refuses a pre-main-sequence star below `0.03` Msun
/// (`init.f90:968-975`), so the relaxes never reach `do_relax_mass`.
#[test]
fn the_pre_ms_relaxes_refuse_a_star_below_the_smallest_buildable_mass() {
    let (cfg, s, dt) = built(1.0);
    let err = relax_after_pre_ms::<Exact>(&cfg, s, &PreMsRelax::mesa(0.02, dt))
        .expect_err("refused");
    assert!(err.to_string().contains("0.03"), "{err}");
}
