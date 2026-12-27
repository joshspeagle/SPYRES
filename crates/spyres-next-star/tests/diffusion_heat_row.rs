// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure's luminosity row with MESA's `eps_diffusion`
//! ([`StarStructure::diffusion_heat`] times the try's
//! [`StepProducts::eps_diffusion`]): a heat source with no partials
//! (`star/private/hydro_energy.f90:249-257`), so only the luminosity row
//! moves, by `-dm * c * eps / l_scale` in each zone, and the Jacobian does
//! not (`#2225`).
#![allow(clippy::float_cmp)]

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Layout, LayoutBuilder, State};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::Micro;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// The toy star's residual off its start state, with the structure's
/// `diffusion_heat` set to `c` and `eps` (erg g^-1 s^-1) as the try's
/// `eps_diffusion` (empty: none); and the block size.
fn residual(c: f64, eps: &[f64]) -> (Vec<f64>, usize, Vec<f64>) {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.diffusion_heat = c;
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    let mut trial: State = start.clone();
    for k in 0..trial.n_zones() {
        trial.ln_t[k] += 1e-3;
        trial.ln_rho[k] -= 2e-3;
    }
    let products = StepProducts {
        eps_diffusion: eps.to_vec(),
        ..StepProducts::default()
    };
    RowContributor::<Exact>::prepare_structure(
        &mut phys, &start, &trial, &products, trial.dt, &mut w,
    )
    .expect("prepare_structure");
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(&phys, &mut lb).expect("declare");
    let layout: Layout = lb.build(|n| n);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let mut x = vec![0.0; nz * nb];
    layout.gather(&trial, &mut x).expect("gather");
    let (d, _) = micro.evaluate(&trial).expect("microphysics");
    let history = vec![x.clone()];
    let stage = StageCoefficients::backward_euler();
    let ctx = AssemblyCtx {
        layout: &layout,
        start: &start,
        trial: &trial,
        derived: &d,
        stage: &stage,
        history: &history,
        low: &[],
        dt: trial.dt,
        extras: &NoExtras,
        products: &products,
        zones: 0..nz,
    };
    let mut scratch = StructureScratch::default();
    RowContributor::<Exact>::prepare_iterate(&phys, &ctx, &mut scratch, &mut w)
        .expect("prepare_iterate");
    let mut f = vec![0.0; nz * nb];
    RowContributor::<Exact>::residual(
        &phys,
        &ctx,
        &x,
        &mut f,
        &mut scratch,
        &mut w,
    )
    .expect("residual");
    (f, nb, trial.dm.clone())
}

#[test]
fn eps_diffusion_moves_only_the_luminosity_row_by_minus_c_dm_eps_and_nothing_at_c_zero(
) {
    let (f0, nb, dm) = residual(0.0, &[]);
    let nz = dm.len();
    let eps: Vec<f64> = (0..nz).map(|k| 1.0 + 0.01 * k as f64).collect();
    // c = 0 (the held start energy with heating on): the product is not
    // read, the rows are unchanged to the bit.
    let (fz, ..) = residual(0.0, &eps);
    assert_eq!(fz, f0);
    let (fp, ..) = residual(1.0, &eps);
    let (fm, ..) = residual(-1.0, &eps);
    // One row per zone moves; the same one in every zone.
    let mut moved = None;
    let mut scale = None;
    for k in 0..nz {
        for r in 0..nb {
            let i = k * nb + r;
            let (dp, dmn) = (fp[i] - f0[i], fm[i] - f0[i]);
            if dp == 0.0 && dmn == 0.0 {
                continue;
            }
            assert_eq!(*moved.get_or_insert(r), r, "zone {k} row {r}");
            // A source lowers `L - L_in - dm (eps + ...)`: c = +1 moves the
            // row down, c = -1 up by as much.
            assert!(dp < 0.0 && dmn > 0.0, "zone {k}: {dp:e} {dmn:e}");
            // Each difference carries the rounding of rows of size up to
            // |f0| + |dp|: a few ulp of that, relative to |dp|.
            let round =
                8.0 * f64::EPSILON * (f0[i].abs() + dp.abs()) / dp.abs();
            assert!(
                (dp + dmn).abs() <= round * dp.abs(),
                "zone {k}: +1 gives {dp:e}, -1 gives {dmn:e}"
            );
            // By dm eps / l_scale, one l_scale for every zone.
            let s = -dp / (dm[k] * eps[k]);
            let (s0, round0) = *scale.get_or_insert((s, round));
            assert!(
                (s - s0).abs() <= (round + round0) * s0.abs(),
                "zone {k}: scale {s:e} against {s0:e}"
            );
        }
    }
    assert!(moved.is_some(), "no row moved");
}
