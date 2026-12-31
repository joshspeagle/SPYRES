// SPDX-License-Identifier: GPL-3.0-or-later
//! The inner boundary of a model with its centre cut out (`#2225` G18).
//!
//! MESA carries a removed core as `M_center`, `R_center` and `L_center`
//! (`star_data`), read by the rows of the innermost cell: the density row
//! through `R_center^3` (`hydro_eqns.f90:567-570`), the luminosity row
//! through `L_center` (`auto_diff_support.f90:897-910`), and every
//! gravitating mass as `m = M_center + q xmstar` (`star_utils.f90:640`).
//! The oracle is the full star itself: cut at a face, the outer part with
//! `M_center`, `R_center` and `L_center` taken from that face has the same
//! rows as the full star's outer part, and the same step.

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    InnerBoundary, Layout, LayoutBuilder, SpeciesMajor, State,
};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_num::dd::Dd;
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::consts::{FOUR_PI, YEAR};
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::{evolve, Micro};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// The outer `k` cells of `s`, the cells below them taken into the inner
/// boundary: their mass summed from `dm` with `s`'s own inner mass, and
/// the radius and luminosity of face `k`.
fn cut(s: &State, k: usize) -> State {
    let ns = s.x.n_species();
    let mut x = SpeciesMajor::zeros(ns, k);
    for sp in 0..ns {
        x.species_mut(sp).copy_from_slice(&s.x.species(sp)[..k]);
    }
    State {
        dm: s.dm[..k].to_vec(),
        ln_rho: s.ln_rho[..k].to_vec(),
        ln_t: s.ln_t[..k].to_vec(),
        ln_r: s.ln_r[..k].to_vec(),
        lum: s.lum[..k].to_vec(),
        vel: s.vel.as_ref().map(|v| v[..k].to_vec()),
        u: s.u.as_ref().map(|v| v[..k].to_vec()),
        j_rot: s.j_rot.as_ref().map(|v| v[..k].to_vec()),
        x,
        inner: InnerBoundary {
            m: s.dm[k..].iter().sum::<f64>() + s.inner.m,
            r: s.ln_r[k].exp(),
            l: s.lum[k],
        },
        fields: Vec::new(),
        ..s.clone()
    }
}

/// A toy star taken `steps` steps on, near equilibrium.
fn settled(cfg: &StarConfig, steps: u64) -> State {
    let toy = ToyConfig::baseline(TOY_MASS).with_resolution(1.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e5 * YEAR;
    let out = evolve::<Exact>(cfg, s, 0.0, steps, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, steps, "stopped early: {}", out.stop);
    out.final_state
}

/// The structure's residual at `trial` off `start` over `start.dt`, and
/// the block size.
fn residual(
    cfg: &StarConfig,
    start: &State,
    trial: &State,
) -> (Vec<f64>, usize) {
    let micro = Micro::new(cfg).expect("microphysics");
    let (d0, _) = micro.evaluate(start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, start, &d0, &mut w).expect("prepare");
    let products = StepProducts::default();
    RowContributor::<Exact>::prepare_structure(
        &mut phys, start, trial, &products, start.dt, &mut w,
    )
    .expect("prepare_structure");
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(&phys, &mut lb).expect("declare");
    let layout: Layout = lb.build(|n| n);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let mut x = vec![0.0; nz * nb];
    layout.gather(trial, &mut x).expect("gather");
    let (d, _) = micro.evaluate(trial).expect("microphysics");
    let history = vec![x.clone()];
    let stage = StageCoefficients::backward_euler();
    let ctx = AssemblyCtx {
        layout: &layout,
        start,
        trial,
        derived: &d,
        stage: &stage,
        history: &history,
        low: &[],
        dt: start.dt,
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
    (f, nb)
}

/// Matches `volume_row`'s `log1p_ad` helper in `physics.rs`.
fn log1p_f64(x: f64) -> f64 {
    if x.abs() < 1.0e-4 {
        x * (1.0
            - x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - x * (0.2 - x / 6.0)))))
    } else {
        Exact::ln(1.0 + x)
    }
}

/// Matches `wind_mesh::ln_dd` for a double-double radius (zero library edits).
fn ln_dd_f64(y: f64) -> Dd {
    const LN2_DD: Dd = Dd {
        hi: std::f64::consts::LN_2,
        lo: 2.319_046_813_846_299_6e-17,
    };
    let y_dd = Dd::from_f64(y);
    let x0 = Dd::from_f64(Exact::ln(y));
    let k = (x0.to_f64() / std::f64::consts::LN_2).round();
    #[allow(clippy::cast_possible_truncation)]
    let ki = k as i32;
    let r = x0 - Dd::from_f64(k) * LN2_DD;
    let mut s = Dd::ONE;
    for n in (1..=18).rev() {
        s = Dd::ONE + r * s / Dd::from_f64(f64::from(n));
    }
    let scale = f64::from_bits(
        u64::try_from(ki + 1023).expect("exp_dd exponent in range") << 52,
    );
    let e0 = Dd {
        hi: s.hi * scale,
        lo: s.lo * scale,
    };
    x0 + (y_dd - e0) / e0
}

/// The radius row of zone `k` of `s` with inner radius `(hi, lo)` and its
/// cube `r3`, matching `physics.rs::volume_row` bit-for-bit.
fn radius_row(
    s: &State,
    k: usize,
    ln_r_in_hi: f64,
    ln_r_in_lo: f64,
    r3: f64,
) -> f64 {
    let rho = Exact::exp(s.ln_rho[k]);
    let dv = (3.0 * s.dm[k] / FOUR_PI) / rho;
    (s.ln_r[k] - ln_r_in_hi) + (0.0 - ln_r_in_lo)
        - (1.0 / 3.0) * log1p_f64(dv / r3)
}

/// Largest `|a - b|` over the first `n` entries, and where.
fn worst(a: &[f64], b: &[f64], n: usize) -> (f64, usize) {
    (0..n)
        .map(|i| ((a[i] - b[i]).abs(), i))
        .fold((0.0, 0), |m, v| if v.0 > m.0 { v } else { m })
}

/// The toy star of the checks: `3 Msun`, whose envelope is radiative, so
/// the rows compare at rounding. In a convective envelope the gradient
/// row reads `gradr - grad_ad`, which turns a one-ulp change of `m` into a
/// change of `1e-10` in `gradT` (measured on the `1.5 Msun` toy).
const TOY_MASS: f64 = 3.0;

/// Place of the radius row in a zone's block.
const RADIUS_ROW: usize = 2;

#[test]
fn a_cut_out_envelope_has_the_full_stars_rows_in_every_kept_cell() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let mut start = settled(&cfg, 3);
    start.dt = 1e3 * YEAR;
    let mut trial = start.clone();
    for k in 0..trial.n_zones() {
        trial.ln_t[k] += 1e-4;
        trial.ln_rho[k] -= 2e-4;
    }
    let nz = start.n_zones();
    let (full, nb) = residual(&cfg, &start, &trial);
    let l_max = |s: &State| s.lum.iter().fold(0.0_f64, |a, l| a.max(l.abs()));
    for k in [nz - 3, nz - 40, nz / 2] {
        let (env_start, env_trial) = (cut(&start, k), cut(&trial, k));
        // The luminosity row (the block's last) is scaled by the largest
        // `|L|` of the start state, which may lie below the cut: put the
        // envelope's on the full star's scale.
        let to_full = l_max(&env_start) / l_max(&start);
        let rows = |a: &State, b: &State| {
            let (mut f, nb_env) = residual(&cfg, a, b);
            assert_eq!(nb_env, nb);
            for z in 0..k {
                f[z * nb + nb - 1] *= to_full;
            }
            f
        };
        let mut env = rows(&env_start, &env_trial);
        // The innermost kept cell's radius row reads `R_center^3` as `r r
        // r`, the full star's as `exp(3 ln r)`. Both rows are formed here
        // from their own cube, must be the engine's bit for bit, and the
        // cut's is replaced by the full star's, so what is left is every
        // other difference.
        let (last, r_c) = (k - 1, env_trial.inner.r);
        let ln_rc = ln_dd_f64(r_c);
        let with_cut =
            radius_row(&trial, last, ln_rc.hi, ln_rc.lo, r_c * r_c * r_c);
        let with_full = radius_row(
            &trial,
            last,
            trial.ln_r[k],
            0.0,
            Exact::exp(3.0 * trial.ln_r[k]),
        );
        let row = last * nb + RADIUS_ROW;
        assert_eq!(env[row], with_cut, "cut at {k}: the cut's radius row");
        assert_eq!(full[row], with_full, "cut at {k}: the full radius row");
        env[row] = with_full;
        // Rounding only: the cut star's masses are `M_center + sum dm` in
        // place of one compensated sum.
        let (d, i) = worst(&env, &full, k * nb);
        let scale = full[..k * nb].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        eprintln!(
            "cut at {k} of {nz}: worst |row diff| {d:e} at row {i} (zone {}), \
             rows up to {scale:e}",
            i / nb
        );
        assert!(d <= 1e-11 * scale, "cut at {k}: {d:e} at row {i}");
        // The inner boundary is read: without it the innermost kept
        // cell's rows are far off.
        let mut bare = (env_start.clone(), env_trial.clone());
        bare.0.inner = InnerBoundary::default();
        bare.1.inner = InnerBoundary::default();
        let (dz, iz) = worst(&rows(&bare.0, &bare.1), &full, k * nb);
        eprintln!(
            "  zero inner boundary: {dz:e} at row {iz} (zone {})",
            iz / nb
        );
        assert!(dz > 1e6 * d, "cut at {k}: zero boundary {dz:e}");
    }
}

#[test]
fn a_cut_out_envelope_stays_in_place_over_a_short_step() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let mut s = settled(&cfg, 20);
    s.dt = 1e-2 * YEAR;
    let nz = s.n_zones();
    let k = nz / 2;
    let one = |st: State| {
        let out =
            evolve::<Exact>(&cfg, st, 0.0, 1, |_, _, _| {}).expect("step");
        assert_eq!(out.steps.len(), 1, "{}", out.stop);
        out
    };
    let full = one(s.clone());
    let env = one(cut(&s, k));
    let (f, e) = (&full.final_state, &env.final_state);
    assert_eq!(f.age, e.age, "the same step");
    assert_eq!(e.n_zones(), k);
    assert_eq!(e.inner, cut(&s, k).inner, "a fixed inner boundary");
    // Largest change of the outer `k` cells over the step: `ln r`, `ln T`
    // and `L / L_start`.
    let change = |a: &State| {
        let d = |x: &[f64], y: &[f64]| {
            (0..k).map(|j| (x[j] - y[j]).abs()).fold(0.0, f64::max)
        };
        let l = (0..k)
            .map(|j| ((a.lum[j] - s.lum[j]) / s.lum[j]).abs())
            .fold(0.0, f64::max);
        [d(&a.ln_r, &s.ln_r), d(&a.ln_t, &s.ln_t), l]
    };
    let (cf, ce) = (change(f), change(e));
    eprintln!(
        "cut at {k} of {nz}, dt {:e} s: change (dlnR, dlnT, dL/L) full {cf:?}, \
         envelope {ce:?}",
        s.dt
    );
    eprintln!(
        "conservative energy error (erg/s): full {:?}, envelope {:?}",
        full.steps[0].energy.map(|v| v.1),
        env.steps[0].energy.map(|v| v.1)
    );
    // Near equilibrium a short step moves the full star's outer part
    // little; the envelope on its fixed inner boundary moves no more.
    for j in 0..3 {
        assert!(
            ce[j] <= 1e-6 && ce[j] <= 10.0 * cf[j].max(1e-12),
            "{ce:?} against {cf:?}"
        );
    }
}
