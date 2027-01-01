// SPDX-License-Identifier: GPL-3.0-or-later
//! A split-burn cell whose integrator cycles at the star's tolerance even
//! from MESA's first substep (`#2348`): its step count does not fall with
//! the step, so a retry reaches `burn_steps_hard_limit` again, while
//! MESA's own tolerance burns it in some 30 steps. With
//! [`OpSplitSettings::mesa_fallback`] the capped cell is burned again at
//! MESA's tolerance and kept.
//!
//! The stored cell is cell 1663 of the start of model 2816 of the last
//! stage of `12M_pre_ms_to_core_collapse` run at half the time step
//! (`time_delta_coeff` 0.5), burned over the first try's step.

use std::sync::Arc;

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_lab::intake::CaseConfig;
use spyres_next_net::split_burn::{
    burn_cell, star_net_info, BurnedCell, SplitBurnControls, SplitBurner,
    RESTART_AFTER_STEPS, STPTRY, TOLERANCE_FACTOR,
};
use spyres_next_num::CostCounters;
use spyres_next_star::opsplit::{OpSplit, OpSplitSettings};
use spyres_next_star::species::StarNetwork;

/// The first try's step (s), and the cell's `ln T` and `ln rho`.
const DT: u64 = 0x402d09d79f5cbbb4;
const LN_T: u64 = 0x4035f053779a0074;
const LN_RHO: u64 = 0x40316fb9e860c216;
/// The cell's mass fractions in network order.
const X: [u64; 22] = [
    0x3d9626782a2f8b4d,
    0x398f398498b74a1a,
    0x3ef6c0207a8c77c9,
    0x39ce684458bccbc4,
    0x3ef76e821fb0d08d,
    0x3e63d5a99dd4a8d5,
    0x3ad3e8a791b4c8b9,
    0x3ec58c331aa7c8c3,
    0x3e28ee7a2d53de12,
    0x3eedda1e2f71c0de,
    0x3fc3da4c83227fdb,
    0x3fbbfd2752368625,
    0x3f9d78e6aa922734,
    0x3f9b9bd1a842b695,
    0x3f133ba358fad9b2,
    0x3f46567810712038,
    0x3ea32b027a535713,
    0x3f83327c3b7b1dc4,
    0x3fd4e73f23fddc31,
    0x3f3f5c652ac3487c,
    0x3fca7a37a42a68a0,
    0x3fc15e3b7062747d,
];

fn case() -> (OpSplitSettings, StarNetwork) {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs
        .join("star/test_suite/12M_pre_ms_to_core_collapse")
        .join("inlist_to_cc_header");
    let c = CaseConfig::read(&header, &inputs).expect("12M to_cc intake");
    let ops = c.config.op_split.expect("the case splits burning");
    let net = StarNetwork::for_config(&c.config).expect("the case's network");
    (ops, net)
}

fn x() -> Vec<f64> {
    X.iter().map(|b| f64::from_bits(*b)).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn burn(
    ops: &OpSplitSettings,
    net: &StarNetwork,
    dt: f64,
    factor: f64,
    h0: Option<f64>,
) -> BurnedCell {
    let c = SplitBurnControls {
        eps: ops.burn.eps * factor,
        odescal: ops.burn.odescal * factor,
        ..ops.burn
    };
    SplitBurner::new(Arc::clone(net.network()))
        .expect("burner")
        .burn(
            &x(),
            f64::from_bits(LN_T),
            f64::from_bits(LN_RHO),
            dt,
            &c,
            h0,
            ops.neu,
        )
        .expect("burn")
}

fn one_cell(n: usize) -> State {
    let mut xs = SpeciesMajor::zeros(n, 1);
    for (s, v) in x().iter().enumerate() {
        xs.set(s, 0, *v);
    }
    State {
        dm: vec![1e30],
        ln_rho: vec![f64::from_bits(LN_RHO)],
        ln_t: vec![f64::from_bits(LN_T)],
        ln_r: vec![20.0],
        lum: vec![1e38],
        vel: None,
        u: None,
        j_rot: None,
        x: xs,
        age: 1e14,
        dt: f64::from_bits(DT),
        model_number: 2815,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    }
}

/// At the star's tolerance the cell reaches the cap after its restart,
/// with the same steps over the first try's step and over a twentieth of
/// it, so no retry can bring it under; MESA's integrator at MESA's
/// tolerance burns it in under 40 steps.
#[test]
fn the_cycling_cell_reaches_the_cap_whatever_the_step_and_not_at_mesas_tolerance(
) {
    let (ops, net) = case();
    assert_eq!(ops.burn.max_steps, 250, "the case's burn_steps_hard_limit");
    assert_eq!(net.species.names().len(), X.len());
    let dt = f64::from_bits(DT);
    let long = burn(&ops, &net, dt, TOLERANCE_FACTOR, None);
    let short = burn(&ops, &net, dt / 20.0, TOLERANCE_FACTOR, None);
    for b in [&long, &short] {
        assert!(b.capped && b.restarted, "steps {}", b.steps);
        assert_eq!(b.steps, RESTART_AFTER_STEPS + ops.burn.max_steps);
    }
    assert_eq!(long.evals, short.evals, "the same steps over either step");
    let mesa = burn(&ops, &net, dt, 1.0, Some(STPTRY));
    assert!(!mesa.capped && mesa.steps < 40, "steps {}", mesa.steps);
    // MESA's integrator (`net_burn`) takes as many steps; the composition
    // differs in its last bits, since the engine's burner integrates the
    // reaction neutrinos (`#2347`) and reads the degeneracy of one
    // equation-of-state call (`#2349`).
    let g = star_net_info(net.network(), [-1.0, -1.0], 1e-7, 3e9);
    let frozen = burn_cell(
        &g,
        net.network().rate_factors(),
        &x(),
        f64::from_bits(LN_T),
        f64::from_bits(LN_RHO),
        dt,
        &ops.burn,
    )
    .expect("frozen burn");
    assert_eq!(mesa.cell.accepted, frozen.accepted);
}

/// With the fallback the split burn keeps MESA's-tolerance burn of the
/// capped cell, scaled to the sum it came in with, and counts every burn; without it the cell stays capped.
#[test]
fn the_fallback_keeps_the_capped_cell_burned_at_mesas_tolerance() {
    let (mut ops, net) = case();
    let dt = f64::from_bits(DT);
    let mesa = burn(&ops, &net, dt, 1.0, Some(STPTRY));
    assert!(ops.mesa_fallback, "the case's intake turns the fallback on");
    for fallback in [false, true] {
        ops.mesa_fallback = fallback;
        let split = OpSplit::new(ops, net.network());
        let mut s = one_cell(X.len());
        let mut work = CostCounters::default();
        split.burn(&mut s, dt, &mut work).expect("split burn");
        let r = split.record().expect("record");
        assert_eq!(r.capped_cells, usize::from(!fallback));
        assert_eq!(r.fallback_cells, usize::from(fallback));
        let own = u64::try_from(mesa.steps).unwrap();
        assert_eq!(
            split.fallback_totals(),
            if fallback { (1, own) } else { (0, 0) }
        );
        if !fallback {
            assert_eq!(r.num_iters, vec![ops.burn.max_steps + 1]);
            continue;
        }
        assert_eq!(r.num_iters, vec![mesa.cell.accepted]);
        assert_eq!(
            work.burn_substeps,
            u64::try_from(
                RESTART_AFTER_STEPS + ops.burn.max_steps + mesa.steps
            )
            .unwrap()
        );
        let x_end: Vec<f64> =
            (0..s.x.n_species()).map(|i| s.x.get(i, 0)).collect();
        // Burning keeps the sum of the mass fractions: the star's split
        // burn scales the burned cell once to the sum it came in with and
        // takes the heat from the scaled mixture (`#2467`).
        let sum_in: f64 = x().iter().sum();
        let scale = sum_in / mesa.cell.x_end.iter().sum::<f64>();
        assert!((scale - 1.0).abs() < 1.0e-6, "scale - 1 = {}", scale - 1.0);
        let kept: Vec<f64> =
            mesa.cell.x_end.iter().map(|v| v * scale).collect();
        assert_eq!(bits(&x_end), bits(&kept));
        let burner =
            SplitBurner::new(Arc::clone(net.network())).expect("burner");
        let heat = burner.q_dy(&x(), &kept) / dt - mesa.cell.eps_neu_total;
        assert_eq!(r.avg_eps[0].to_bits(), heat.to_bits());
    }
}
