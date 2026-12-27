// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure's fused residual and Jacobian (`#2225`): the one dual
//! pass of `residual_and_jacobian` gives every entry of `f` and of the
//! Jacobian bit for bit as the separate `residual` and `jacobian` calls,
//! on the pool and serially.
//!
//! The stars are the toy's relaxed ZAMS models (the eight species of
//! `basic.net`, no capture needed), with this star's microphysics. Each
//! trial is moved off its start so the time differences are not zero:
//! `ln T` and `ln rho` by up to 3e-3 in zigzags over the zones, and
//! hydrogen burnt to helium in the inner 30% of the zones (an evolved
//! core). The 16 Msun star has zones on the table, on `Skye` alone and on
//! the blend of the two (its centre lies above log T 7.3); the 1.5 Msun star
//! is on the table throughout (a second, cooler star, with its own
//! convection zones). The test checks those routes before it compares.
//!
//! One test per file: the zone pool is sized once per process, from
//! `SPYRES_NEXT_THREADS`, which the test sets before first use.

use spyres_chem::NuclideCatalog;
use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{LayoutBuilder, State};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_eos::fast::Route;
use spyres_next_eos::FastEos;
use spyres_next_num::linear::BlockTridiagonal;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::Micro;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

const NAMES: [&str; 8] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];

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

/// Zones of `s` per EOS route: table, `Skye`, blend, frozen.
fn routes(s: &State) -> [usize; 4] {
    let cat = NuclideCatalog::builtin_ref();
    let ids = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let eos = FastEos::new(ids).expect("EOS");
    let mut n = [0; 4];
    let mut xa = [0.0; 8];
    for k in 0..s.n_zones() {
        for (i, x) in xa.iter_mut().enumerate() {
            *x = s.x.get(i, k);
        }
        let z = eos.eval_zone(s.ln_rho[k], s.ln_t[k], &xa, k).expect("EOS");
        n[match z.route {
            Route::Table => 0,
            Route::Skye => 1,
            Route::SkyeBlend => 2,
            Route::Frozen => 3,
        }] += 1;
    }
    n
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

/// Compares the fused and separate calls on the star of `mass` over the
/// whole star at once (the pool) and in ranges of 64 zones (serial).
fn compare(mass: f64, want_blend: bool) {
    let (start, trial) = star(mass);
    let nz = trial.n_zones();
    let [table, skye, blend, frozen] = routes(&trial);
    println!(
        "{mass} Msun: {nz} zones; EOS routes table {table}, Skye {skye}, \
         blend {blend}, frozen {frozen}"
    );
    assert!(nz > 64, "the pool path needs more than 64 zones, got {nz}");
    if want_blend {
        assert!(blend > 0, "no zone on the EOS blend");
        assert!(skye > 0, "no zone on Skye alone");
    }
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.alpha = 1.89;
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d0, _) = micro.evaluate(&start).expect("microphysics at the start");
    let (d, _) = micro.evaluate(&trial).expect("microphysics at the trial");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        &start,
        &trial,
        &StepProducts::default(),
        trial.dt,
        &mut w,
    )
    .expect("prepare_structure");
    let whole: Vec<_> = std::iter::once(0..nz).collect();
    let chunks: Vec<_> =
        (0..nz).step_by(64).map(|a| a..(a + 64).min(nz)).collect();
    for (what, ranges) in [("pool", &whole[..]), ("serial", &chunks[..])] {
        let sep = rows(&phys, &start, &trial, &d, ranges, false);
        let fus = rows(&phys, &start, &trial, &d, ranges, true);
        for (name, (a, b)) in ["f", "lower", "diag", "upper"]
            .iter()
            .zip(sep.iter().zip(&fus))
        {
            let nonzero = a.iter().filter(|v| **v != 0).count();
            assert!(nonzero > 0, "{mass} Msun {what}: {name} is all zero");
            let diff: Vec<usize> = a
                .iter()
                .zip(b)
                .enumerate()
                .filter(|(_, (p, q))| p != q)
                .map(|(i, _)| i)
                .collect();
            assert!(
                diff.is_empty(),
                "{mass} Msun {what}: {} of {} entries of {name} differ, first \
                 at {:?}",
                diff.len(),
                a.len(),
                diff.first()
            );
        }
    }
}

#[test]
fn the_fused_structure_pass_gives_the_separate_residual_and_jacobian_bit_for_bit(
) {
    std::env::set_var("SPYRES_NEXT_THREADS", "4");
    assert!(
        spyres_next_micro::pool::global().threads() >= 2,
        "the zone pool was sized before this test could ask for 4 threads"
    );
    compare(16.0, true);
    compare(1.5, false);
}
