// SPDX-License-Identifier: GPL-3.0-or-later
//! A split-burn cell whose step-size control cycles (`#2348`, `#2368`):
//! its burn from the rate time starts again from MESA's first substep,
//! and a cell that reaches `burn_steps_hard_limit` makes the timestep
//! limits retry the try instead of keeping a truncated burn.
//!
//! The stored cells are cells 1593 and 1594 of the start of model 2545 on
//! the last stage of `20M_pre_ms_to_core_collapse`, burned over `2.19 s`
//! on the case's network as the star sets it up. At the star's tolerance
//! factor, from the rate time, cell 1593 took 455 integrator steps, above
//! the case's cap of 250. It now starts again from MESA's first substep
//! after [`RESTART_AFTER_STEPS`] and finishes below the cap; cell 1594
//! never reaches it. The cap test lowers the cap below the restart so
//! that cell 1593 reaches it.

use std::sync::Arc;

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_engine::time::{LimitVerdict, TimestepLimits};
use spyres_next_lab::intake::CaseConfig;
use spyres_next_net::split_burn::{
    BurnedCell, SplitBurnControls, SplitBurner, RESTART_AFTER_STEPS, STPTRY,
    TOLERANCE_FACTOR,
};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::mesa_limits::{MesaLimitControls, MesaLimits};
use spyres_next_star::opsplit::{OpSplit, OpSplitSettings};
use spyres_next_star::species::StarNetwork;

/// The step the cells are burned over (s).
const DT: f64 = 2.19;

struct Cell {
    ln_t: f64,
    ln_rho: f64,
    x: &'static [(&'static str, f64)],
}

const CELL_1593: Cell = Cell {
    ln_t: 2.194_321_768_306_751_61e1,
    ln_rho: 1.720_968_905_849_406_38e1,
    x: &[
        ("neut", 1.218_888_199_543_859_21e-12),
        ("h1", 2.126_748_439_482_141_27e-31),
        ("prot", 8.426_475_614_127_958_27e-6),
        ("he3", 2.999_988_625_531_151_24e-30),
        ("he4", 7.413_479_131_875_977_80e-6),
        ("c12", 4.338_778_346_422_453_11e-8),
        ("n14", 3.281_678_698_858_530_64e-27),
        ("o16", 4.032_758_318_912_544_54e-6),
        ("ne20", 2.769_898_832_234_781_12e-9),
        ("mg24", 2.382_422_148_332_871_13e-5),
        ("si28", 2.922_596_607_372_304_76e-1),
        ("s32", 1.772_006_284_883_775_60e-1),
        ("ar36", 3.916_120_931_198_908_97e-2),
        ("ca40", 3.151_493_003_708_714_94e-2),
        ("ti44", 5.628_365_332_949_830_60e-5),
        ("cr48", 4.688_043_599_317_414_95e-4),
        ("cr60", 2.690_580_170_766_157_60e-8),
        ("fe52", 5.933_865_768_683_619_33e-3),
        ("fe54", 2.483_721_503_104_870_11e-1),
        ("fe56", 1.391_052_033_460_748_86e-4),
        ("co56", 1.199_448_020_392_409_75e-1),
        ("ni56", 8.490_479_009_104_565_10e-2),
    ],
};

const CELL_1594: Cell = Cell {
    ln_t: 2.193_474_642_694_360_45e1,
    ln_rho: 1.721_656_909_855_683_18e1,
    x: &[
        ("neut", 7.933_520_312_976_748_74e-13),
        ("h1", 2.724_491_451_091_322_88e-31),
        ("prot", 5.847_551_096_038_459_72e-6),
        ("he3", 2.999_993_243_924_194_85e-30),
        ("he4", 5.059_744_634_193_777_36e-6),
        ("c12", 3.156_010_085_941_257_68e-8),
        ("n14", 2.117_064_922_039_665_57e-27),
        ("o16", 3.228_477_912_523_286_38e-6),
        ("ne20", 1.991_849_612_439_634_41e-9),
        ("mg24", 2.001_187_639_978_683_03e-5),
        ("si28", 2.928_145_741_064_948_07e-1),
        ("s32", 1.769_446_308_402_768_95e-1),
        ("ar36", 3.830_191_127_252_136_06e-2),
        ("ca40", 3.096_195_998_557_864_72e-2),
        ("ti44", 4.920_776_200_589_072_39e-5),
        ("cr48", 4.194_163_516_557_390_71e-4),
        ("cr60", 2.811_911_765_217_039_01e-8),
        ("fe52", 5.443_270_835_726_430_82e-3),
        ("fe54", 2.516_629_643_424_638_24e-1),
        ("fe56", 1.276_729_425_721_066_63e-4),
        ("co56", 1.199_556_774_772_720_10e-1),
        ("ni56", 8.328_450_476_151_773_31e-2),
    ],
};

/// The case's configuration and network as the star sets it up.
fn case() -> (OpSplitSettings, StarNetwork) {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs
        .join("star/test_suite/20M_pre_ms_to_core_collapse")
        .join("inlist_to_cc_header");
    let c = CaseConfig::read(&header, &inputs).expect("20M to_cc intake");
    let ops = c.config.op_split.expect("the case splits burning");
    let net = StarNetwork::for_config(&c.config).expect("the case's network");
    (ops, net)
}

/// The cell's mass fractions in network order.
fn mass_fractions(net: &StarNetwork, c: &Cell) -> Vec<f64> {
    let names = net.species.names();
    assert_eq!(names.len(), c.x.len(), "species of the stored cell");
    names
        .iter()
        .map(|n| {
            c.x.iter()
                .find(|(s, _)| s == n)
                .unwrap_or_else(|| panic!("{n} not stored"))
                .1
        })
        .collect()
}

fn controls(ops: &OpSplitSettings, factor: f64) -> SplitBurnControls {
    SplitBurnControls {
        eps: ops.burn.eps * factor,
        odescal: ops.burn.odescal * factor,
        ..ops.burn
    }
}

fn burn(
    ops: &OpSplitSettings,
    net: &StarNetwork,
    c: &Cell,
    factor: f64,
) -> BurnedCell {
    let x = mass_fractions(net, c);
    SplitBurner::new(Arc::clone(net.network()))
        .expect("burner")
        .burn(
            &x,
            c.ln_t,
            c.ln_rho,
            DT,
            &controls(ops, factor),
            None,
            ops.neu,
        )
        .expect("burn")
}

/// A one-cell state holding `c` (only what the split burn and the limits
/// read is meaningful).
fn one_cell(net: &StarNetwork, c: &Cell) -> State {
    let x = mass_fractions(net, c);
    let mut xs = SpeciesMajor::zeros(x.len(), 1);
    for (s, v) in x.iter().enumerate() {
        xs.set(s, 0, *v);
    }
    State {
        dm: vec![1e30],
        ln_rho: vec![c.ln_rho],
        ln_t: vec![c.ln_t],
        ln_r: vec![20.0],
        lum: vec![1e38],
        vel: None,
        u: None,
        j_rot: None,
        x: xs,
        age: 1e14,
        dt: DT,
        model_number: 2544,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The burned composition and heat as the star keeps them: burning keeps
/// the sum of the mass fractions, so the split burn scales the burned cell
/// once to the sum it came in with and takes the heat from the scaled
/// mixture (`#2467`).
fn kept(net: &StarNetwork, c: &Cell, b: &BurnedCell) -> (Vec<f64>, f64) {
    let x = mass_fractions(net, c);
    let scale = x.iter().sum::<f64>() / b.cell.x_end.iter().sum::<f64>();
    assert!((scale - 1.0).abs() < 1.0e-6, "scale - 1 = {}", scale - 1.0);
    let end: Vec<f64> = b.cell.x_end.iter().map(|v| v * scale).collect();
    let burner = SplitBurner::new(Arc::clone(net.network())).expect("burner");
    let heat = burner.q_dy(&x, &end) / DT - b.cell.eps_neu_total;
    (end, heat)
}

#[test]
fn cell_1593_restarts_from_mesas_first_substep_at_the_star_factor_and_is_kept()
{
    let (ops, net) = case();
    assert_eq!(ops.burn.max_steps, 250, "the case's burn_steps_hard_limit");
    let star = burn(&ops, &net, &CELL_1593, TOLERANCE_FACTOR);
    assert!(star.restarted && !star.capped, "steps {}", star.steps);
    // The kept burn is the burn from MESA's first substep.
    let x = mass_fractions(&net, &CELL_1593);
    let mesa = SplitBurner::new(Arc::clone(net.network()))
        .expect("burner")
        .burn(
            &x,
            CELL_1593.ln_t,
            CELL_1593.ln_rho,
            DT,
            &controls(&ops, TOLERANCE_FACTOR),
            Some(STPTRY),
            ops.neu,
        )
        .expect("burn");
    assert!(mesa.steps < 40, "steps from STPTRY {}", mesa.steps);
    assert_eq!(star.steps, RESTART_AFTER_STEPS + mesa.steps);
    assert_eq!(bits(&star.cell.x_end), bits(&mesa.cell.x_end));
    // At the factors around, the burn from the rate time finishes.
    for factor in [0.1, 0.01] {
        let b = burn(&ops, &net, &CELL_1593, factor);
        assert!(!b.restarted && b.steps < 40, "factor {factor}: {}", b.steps);
    }

    // The split burn of the star keeps the restarted burn, with no
    // cap, and counts both burns.
    let split = OpSplit::new(ops, net.network());
    let mut s = one_cell(&net, &CELL_1593);
    let mut work = CostCounters::default();
    split.burn(&mut s, DT, &mut work).expect("split burn");
    let r = split.record().expect("record");
    assert_eq!(r.capped_cells, 0);
    assert_eq!(r.num_iters, vec![star.cell.accepted]);
    assert_eq!(work.burn_substeps, u64::try_from(star.steps).unwrap());
    assert_eq!(r.evals, star.evals);
    let x_end: Vec<f64> = (0..s.x.n_species()).map(|i| s.x.get(i, 0)).collect();
    let (end, heat) = kept(&net, &CELL_1593, &star);
    assert_eq!(bits(&x_end), bits(&end));
    assert_eq!(r.avg_eps[0].to_bits(), heat.to_bits());
}

#[test]
fn a_cell_below_the_cap_keeps_its_first_burn_scaled_to_its_sum() {
    let (ops, net) = case();
    let star = burn(&ops, &net, &CELL_1594, TOLERANCE_FACTOR);
    assert!(!star.capped);
    let split = OpSplit::new(ops, net.network());
    let mut s = one_cell(&net, &CELL_1594);
    let mut work = CostCounters::default();
    split.burn(&mut s, DT, &mut work).expect("split burn");
    let r = split.record().expect("record");
    assert_eq!(r.capped_cells, 0);
    assert_eq!(r.num_iters, vec![star.cell.accepted]);
    assert_eq!(work.burn_substeps, u64::try_from(star.steps).unwrap());
    let x_end: Vec<f64> = (0..s.x.n_species()).map(|i| s.x.get(i, 0)).collect();
    let (end, heat) = kept(&net, &CELL_1594, &star);
    assert_eq!(bits(&x_end), bits(&end));
    assert_eq!(r.avg_eps[0].to_bits(), heat.to_bits());
}

#[test]
fn a_capped_cell_makes_the_limits_retry_the_try() {
    let (mut ops, net) = case();
    // A cap of 20 steps, below the restart, which cell 1593 reaches.
    ops.burn.max_steps = 20;
    let split = Arc::new(OpSplit::new(ops, net.network()));
    let start = one_cell(&net, &CELL_1593);
    let mut end = start.clone();
    let mut work = CostCounters::default();
    split.burn(&mut end, DT, &mut work).expect("split burn");
    let r = split.record().expect("record");
    assert_eq!(r.capped_cells, 1);
    assert_eq!(r.num_iters, vec![21]);
    // With the limits off, on the first model, as with them on.
    for enabled in [false, true] {
        let mut limits = MesaLimits::new(
            enabled,
            MesaLimitControls::default(),
            None,
            Arc::clone(&net.species),
        )
        .with_split_burn(Some(ops.min_t))
        .with_op_split(Some(Arc::clone(&split)));
        let mut caps = Vec::new();
        <MesaLimits as TimestepLimits<Exact>>::limits(
            &mut limits,
            &start,
            &end,
            DT,
            &mut caps,
        );
        let v = <MesaLimits as TimestepLimits<Exact>>::verdict(&mut limits);
        assert!(
            matches!(
                v,
                LimitVerdict::Retry {
                    control: "num_burn_solver_steps hard limit",
                    ..
                }
            ),
            "enabled {enabled}: {v:?}"
        );
    }
}
