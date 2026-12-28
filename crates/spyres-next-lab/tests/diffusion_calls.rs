// SPDX-License-Identifier: GPL-3.0-or-later
//! Element diffusion in `n` calls per step with the convective core mixed
//! between them (`#2411`), on the saved start of a main-sequence case with
//! settling: one call is MESA's step bit for bit, and `n` calls conserve
//! each species' mass and give a diffusion heat that sums the calls.

use std::path::PathBuf;

use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::Transport;
use spyres_next_lab::intake::start::validate_saved_mod_start;
use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::element_diffusion::star_step::diffuse;
use spyres_next_star::element_diffusion::transport::{
    eps_diffusion, MixingAndDiffusion,
};
use spyres_next_star::init_mod::load_mod_file;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;

/// A step of about 5 Myr (s), the case's main-sequence step.
const DT: f64 = 1.5e14;

struct Start {
    config: spyres_next_star::StarConfig,
    state: State,
    derived: Derived,
}

fn start() -> Start {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header: PathBuf = mesa
        .join("star/test_suite/1.5M_with_diffusion")
        .join("inlist_1.5M_with_diffusion_header");
    let c = CaseConfig::read(&header, &mesa).expect("read case");
    let spec =
        validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
            .expect("saved start");
    let sp = Species::of_net_name(&c.config.net_name).expect("species");
    let loaded =
        load_mod_file(&spec.path, &sp, &spec.overrides).expect("load mod");
    let micro = Micro::new(&c.config).expect("micro");
    let (derived, _) = micro.evaluate(&loaded.state).expect("evaluate");
    Start {
        config: c.config,
        state: loaded.state,
        derived,
    }
}

fn transport(s: &Start, calls: usize, form_eps: bool) -> MixingAndDiffusion {
    let mut cfg = s.config.clone();
    cfg.diffusion_calls = calls;
    let micro = Micro::new(&cfg).expect("micro");
    let mut t = cfg.components(micro.eos, micro.kap, micro.net).transport;
    t.diffusion.as_mut().expect("diffusion on").form_eps = form_eps;
    t
}

fn bits(x: &State) -> Vec<u64> {
    let ns = x.x.n_species();
    (0..ns)
        .flat_map(|j| x.x.species(j).iter().map(|v| v.to_bits()))
        .collect()
}

/// Each species' mass (g, per species).
fn masses(s: &State) -> Vec<f64> {
    (0..s.x.n_species())
        .map(|j| s.dm.iter().zip(s.x.species(j)).map(|(m, x)| m * x).sum())
        .collect()
}

/// The innermost cell of the core the formed mixing classes convective
/// (`None`: no core).
fn core_start(class: &[MixClass]) -> Option<usize> {
    let nz = class.len();
    (class[nz - 1] == MixClass::Convective).then(|| {
        (1..nz)
            .rev()
            .find(|&k| class[k] != MixClass::Convective)
            .unwrap_or(0)
    })
}

#[test]
fn one_call_per_step_is_the_single_call_step_bit_for_bit() {
    let s = start();
    assert!(s.state.j_rot.is_none(), "no rotation: no omega half-step");
    let mut t = transport(&s, 1, true);
    let mut got = s.state.clone();
    let mut work = CostCounters::default();
    <MixingAndDiffusion as Transport<Exact>>::split_step(
        &mut t,
        &mut got,
        &s.derived,
        &StepProducts::default(),
        DT,
        &mut work,
    )
    .expect("split step");
    let mut got_out = StepProducts::default();
    <MixingAndDiffusion as Transport<Exact>>::write_products(&t, &mut got_out);

    // The step as it was: form, one call over the step, its heat, apply.
    let mut r = transport(&s, 1, true);
    let mut want = s.state.clone();
    let formed = r
        .mixing
        .form::<Exact>(&want, &s.derived, DT, &mut work)
        .expect("form");
    let before = want.x.clone();
    let d = r.diffusion.as_ref().expect("diffusion");
    diffuse::<Exact>(
        &d.setup,
        &mut want,
        &s.derived,
        &formed.d_face,
        &formed.grad_t,
        &d.eos,
        &d.species_a,
        &d.species_z,
        &d.rep,
        DT,
        1.0,
        // The convective core as one node, as the step passes it.
        core_start(&formed.class).map(|kb| (kb, None)),
    )
    .expect("diffuse");
    let eps = eps_diffusion(&d.eos, &want, &before, d.species_a.len(), DT)
        .expect("eps");
    r.mixing
        .apply::<Exact>(&mut want, &formed, DT, &mut work)
        .expect("apply");
    assert_eq!(bits(&got), bits(&want), "composition after the step");
    let eb: Vec<u64> = eps.iter().map(|v| v.to_bits()).collect();
    let gb: Vec<u64> =
        got_out.eps_diffusion.iter().map(|v| v.to_bits()).collect();
    assert_eq!(gb, eb, "eps_diffusion");
}

#[test]
fn eight_calls_conserve_each_species_mass_and_mix_the_core_between_calls() {
    let s = start();
    let mut work = CostCounters::default();
    let mut worst = [0.0_f64; 2];
    let mut changed = [0.0_f64; 2];
    for (i, n) in [1, 8].into_iter().enumerate() {
        let mut t = transport(&s, n, false);
        let mut x = s.state.clone();
        let formed = t
            .mixing
            .form::<Exact>(&x, &s.derived, DT, &mut work)
            .expect("form");
        let kb = core_start(&formed.class).expect("a convective core");
        assert!(kb + 10 < x.n_zones(), "core of more than ten cells");
        t.diffuse_step::<Exact>(&mut x, &s.derived, &formed, DT)
            .expect("diffuse");
        let m0 = masses(&s.state);
        let m1 = masses(&x);
        let total: f64 = s.state.dm.iter().sum();
        for (a, b) in m0.iter().zip(&m1) {
            worst[i] = worst[i].max((a - b).abs() / total);
        }
        changed[i] = (0..x.n_zones())
            .map(|k| (x.x.get(0, k) - s.state.x.get(0, k)).abs())
            .fold(0.0, f64::max);
        if n > 1 {
            // The last call follows a core mix, so the core holds that
            // mean plus one call's change: no stair at the core edge from
            // eight calls' settling against an unmixed core.
            let h: Vec<f64> =
                (kb..x.n_zones()).map(|k| x.x.get(0, k)).collect();
            let spread = h.iter().copied().fold(f64::MIN, f64::max)
                - h.iter().copied().fold(f64::MAX, f64::min);
            assert!(spread < changed[0], "core spread {spread:e}");
        }
    }
    println!(
        "species mass drift / M: n=1 {:e}, n=8 {:e}",
        worst[0], worst[1]
    );
    println!(
        "largest X change: n=1 {:e}, n=8 {:e}",
        changed[0], changed[1]
    );
    assert!(changed[0] > 0.0 && changed[1] > 0.0, "diffusion acted");
    assert!(worst[1] < 1e-14, "species mass drift {:e} of M", worst[1]);
}

#[test]
fn eight_calls_heat_is_each_calls_own_change_summed_over_the_step() {
    let s = start();
    let mut work = CostCounters::default();
    let mut t = transport(&s, 8, true);
    let mut x = s.state.clone();
    let formed = t
        .mixing
        .form::<Exact>(&x, &s.derived, DT, &mut work)
        .expect("form");
    let kb = core_start(&formed.class).expect("a convective core");
    t.diffuse_step::<Exact>(&mut x, &s.derived, &formed, DT)
        .expect("diffuse");
    let mut out = StepProducts::default();
    <MixingAndDiffusion as Transport<Exact>>::write_products(&t, &mut out);
    let d = t.diffusion.as_ref().expect("diffusion");
    // Outside the core no mixing comes between the calls, so the calls'
    // changes telescope to the whole step's.
    let whole = eps_diffusion(&d.eos, &x, &s.state.x, d.species_a.len(), DT)
        .expect("eps");
    let scale = whole[..kb].iter().map(|v| v.abs()).fold(0.0, f64::max);
    assert!(scale > 0.0, "diffusion heat outside the core");
    let worst = (0..kb)
        .map(|k| (out.eps_diffusion[k] - whole[k]).abs())
        .fold(0.0, f64::max);
    println!(
        "eps outside the core: largest {scale:e}, sum-of-calls gap {worst:e}"
    );
    assert!(worst <= 1e-9 * scale, "gap {worst:e} against {scale:e}");
}

#[test]
fn without_a_convective_core_eight_calls_are_the_single_call_bit_for_bit() {
    let s = start();
    let mut work = CostCounters::default();
    let mut runs = Vec::new();
    for n in [1, 8] {
        let mut t = transport(&s, n, true);
        let mut x = s.state.clone();
        let mut formed = t
            .mixing
            .form::<Exact>(&x, &s.derived, DT, &mut work)
            .expect("form");
        // The same star with the core's faces classed radiative: the
        // formed mixing then has no convective core.
        let kb = core_start(&formed.class).expect("a convective core");
        for c in &mut formed.class[kb..] {
            *c = MixClass::None;
        }
        assert!(core_start(&formed.class).is_none());
        t.diffuse_step::<Exact>(&mut x, &s.derived, &formed, DT)
            .expect("diffuse");
        let mut out = StepProducts::default();
        <MixingAndDiffusion as Transport<Exact>>::write_products(&t, &mut out);
        let calls = t
            .diffusion
            .as_ref()
            .expect("diffusion")
            .calls
            .lock()
            .map_or(0, |c| c.len());
        let eps: Vec<u64> =
            out.eps_diffusion.iter().map(|v| v.to_bits()).collect();
        runs.push((bits(&x), eps, calls));
    }
    assert_eq!(runs[0].2, 1, "one call at n = 1");
    assert_eq!(runs[1].2, 1, "one call at n = 8 without a core");
    assert_eq!(runs[0].0, runs[1].0, "composition");
    assert_eq!(runs[0].1, runs[1].1, "eps_diffusion");
}

#[test]
fn disabled_diffusion_skips_diffuse_step_and_clears_heating() {
    let s = start();
    let mut t = transport(&s, 1, true);
    assert!(t.is_diffusion_enabled());
    t.diffusion
        .as_ref()
        .expect("diffusion")
        .enabled
        .store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(!t.is_diffusion_enabled());

    let mut x = s.state.clone();
    let mut work = CostCounters::default();
    let formed = t
        .mixing
        .form::<Exact>(&x, &s.derived, DT, &mut work)
        .expect("form");
    t.diffuse_step::<Exact>(&mut x, &s.derived, &formed, DT)
        .expect("disabled diffuse_step");
    let mut out = StepProducts::default();
    <MixingAndDiffusion as Transport<Exact>>::write_products(&t, &mut out);
    assert_eq!(bits(&x), bits(&s.state));
    assert!(out.eps_diffusion.is_empty());
    assert!(out.eps_wd_sedimentation.is_empty());
}
