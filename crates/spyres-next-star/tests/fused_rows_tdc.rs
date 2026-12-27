// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure's fused residual and Jacobian with time-dependent
//! convection (`#2225`): as `fused_rows.rs`, the one dual pass of
//! `residual_and_jacobian` gives every entry of `f` and of the Jacobian
//! bit for bit as the separate `residual` and `jacobian` calls, on the
//! pool and serially, here with `MLT_option = 'TDC'` and start speeds on
//! every convective face (the start's own Henyey speeds), so that the
//! rows take the TDC kernel and its partials. The test checks that TDC
//! reaches the rows: the residual differs from the Henyey rows'.
//!
//! The star is the toy's relaxed 1.5 Msun ZAMS model (the eight species
//! of `basic.net`, no capture needed), moved off its start as in
//! `fused_rows.rs`. One test per file: the zone pool is sized once per
//! process, from `SPYRES_NEXT_THREADS`, which the test sets before first
//! use.

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{LayoutBuilder, State};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_num::linear::BlockTridiagonal;
use spyres_next_num::{CostCounters, Exact, Real};
use spyres_next_star::consts::YEAR;
use spyres_next_star::mlt::MltOption;
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::Micro;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// The toy ZAMS star of `mass` (Msun) as the start, and its trial: moved
/// in `ln T`, `ln rho` and the inner composition.
#[allow(clippy::cast_precision_loss)]
fn star(mass: f64) -> (State, State) {
    let toy = ToyConfig::baseline(mass).with_resolution(1.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let mut trial = start.clone();
    let nz = trial.n_zones();
    for k in 0..nz {
        let u = k as f64 / nz as f64;
        // Zigzags of periods 11 and 7 zones, in [-1, 1].
        let (a, b) = ((k % 11) as f64 / 5.0 - 1.0, (k % 7) as f64 / 3.0 - 1.0);
        trial.ln_t[k] += 3e-3 * a;
        trial.ln_rho[k] += 2e-3 * b;
        if u > 0.7 {
            let h = trial.x.get(0, k);
            trial.x.set(0, k, 0.5 * h);
            trial.x.set(2, k, trial.x.get(2, k) + 0.5 * h);
        }
    }
    (start, trial)
}

/// `f` and the three Jacobian bands of the trial's structure rows over
/// `ranges`, as bit patterns, by the fused call (`fused`) or by the two
/// separate calls.
fn rows(
    phys: &StarStructure,
    start: &State,
    trial: &State,
    d: &spyres_next_engine::state::Derived,
    ranges: &[std::ops::Range<usize>],
    fused: bool,
) -> [Vec<u64>; 4] {
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(phys, &mut lb).expect("declare");
    let layout = lb.build(|n| n);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let mut x = vec![0.0; nz * nb];
    layout.gather(trial, &mut x).expect("gather");
    let history = vec![x.clone()];
    let stage = StageCoefficients::backward_euler();
    let products = StepProducts::default();
    let ctx = AssemblyCtx {
        layout: &layout,
        start,
        trial,
        derived: d,
        stage: &stage,
        history: &history,
        low: &[],
        dt: trial.dt,
        extras: &NoExtras,
        products: &products,
        zones: 0..nz,
    };
    let mut scratch = StructureScratch::default();
    let mut w = CostCounters::default();
    RowContributor::<Exact>::prepare_iterate(phys, &ctx, &mut scratch, &mut w)
        .expect("prepare_iterate");
    let mut f = vec![0.0; nz * nb];
    let mut jac = BlockTridiagonal::zeros(nz, nb);
    for r in ranges {
        let ctx = AssemblyCtx {
            zones: r.clone(),
            ..ctx
        };
        if fused {
            RowContributor::<Exact>::residual_and_jacobian(
                phys,
                &ctx,
                &x,
                &mut f,
                &mut jac,
                &mut scratch,
                &mut w,
            )
            .expect("fused");
        } else {
            RowContributor::<Exact>::residual(
                phys,
                &ctx,
                &x,
                &mut f,
                &mut scratch,
                &mut w,
            )
            .expect("residual");
            RowContributor::<Exact>::jacobian(
                phys,
                &ctx,
                &x,
                &mut jac,
                &mut scratch,
                &mut w,
            )
            .expect("jacobian");
        }
    }
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect();
    [
        bits(&f),
        bits(&jac.lower),
        bits(&jac.diag),
        bits(&jac.upper),
    ]
}

/// The structure of `cfg` prepared for the step from `start` to `trial`.
fn structure(
    cfg: &StarConfig,
    micro: &Micro,
    start: &State,
    trial: &State,
) -> StarStructure {
    let (d0, _) = micro.evaluate(start).expect("microphysics at the start");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, start, &d0, &mut w).expect("prepare");
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        start,
        trial,
        &StepProducts::default(),
        trial.dt,
        &mut w,
    )
    .expect("prepare_structure");
    phys
}

#[test]
fn the_fused_structure_pass_with_tdc_gives_the_separate_residual_and_jacobian_bit_for_bit(
) {
    std::env::set_var("SPYRES_NEXT_THREADS", "4");
    assert!(
        spyres_next_micro::pool::global().threads() >= 2,
        "the zone pool was sized before this test could ask for 4 threads"
    );
    let (mut start, mut trial) = star(1.5);
    let nz = trial.n_zones();
    assert!(nz > 64, "the pool path needs more than 64 zones, got {nz}");
    let mut henyey = StarConfig::new("basic.net", 0.02, 1.89);
    henyey.conv.alpha = 1.89;
    let micro = Micro::new(&henyey).expect("microphysics");
    // Start speeds: the start's own Henyey speeds, one per face (face 0,
    // the surface, takes face 1's).
    let (d0, _) = micro.evaluate(&start).expect("microphysics at the start");
    let prof = spyres_next_star::mixing::face_profile::<Exact>(
        &start,
        &d0,
        henyey.conv,
    );
    let mut v: Vec<f64> = prof.iter().map(|(_, f)| f.v_c.val()).collect();
    v[0] = v[1];
    let convective = v.iter().filter(|x| **x > 0.0).count();
    println!("1.5 Msun: {nz} zones, {convective} faces with a start speed");
    assert!(convective > 20, "only {convective} convective faces");
    spyres_next_star::conv_speed::store(&mut start, v.clone());
    spyres_next_star::conv_speed::store(&mut trial, v);
    let mut cfg = henyey.clone();
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha));
    let (d, _) = micro.evaluate(&trial).expect("microphysics at the trial");
    let phys = structure(&cfg, &micro, &start, &trial);
    let whole: Vec<_> = std::iter::once(0..nz).collect();
    let chunks: Vec<_> =
        (0..nz).step_by(64).map(|a| a..(a + 64).min(nz)).collect();
    // TDC reaches the rows.
    let hen = structure(&henyey, &micro, &start, &trial);
    let f_hen = rows(&hen, &start, &trial, &d, &whole, false);
    let f_tdc = rows(&phys, &start, &trial, &d, &whole, false);
    let moved = f_hen[0]
        .iter()
        .zip(&f_tdc[0])
        .filter(|(a, b)| a != b)
        .count();
    println!("residual entries that differ from Henyey's: {moved}");
    assert!(moved > 10, "TDC changed only {moved} residual entries");
    for (what, ranges) in [("pool", &whole[..]), ("serial", &chunks[..])] {
        let sep = rows(&phys, &start, &trial, &d, ranges, false);
        let fus = rows(&phys, &start, &trial, &d, ranges, true);
        for (name, (a, b)) in ["f", "lower", "diag", "upper"]
            .iter()
            .zip(sep.iter().zip(&fus))
        {
            let nonzero = a.iter().filter(|v| **v != 0).count();
            assert!(nonzero > 0, "{what}: {name} is all zero");
            let diff: Vec<usize> = a
                .iter()
                .zip(b)
                .enumerate()
                .filter(|(_, (p, q))| p != q)
                .map(|(i, _)| i)
                .collect();
            assert!(
                diff.is_empty(),
                "{what}: {} of {} entries of {name} differ, first at {:?}",
                diff.len(),
                a.len(),
                diff.first()
            );
        }
    }
}
