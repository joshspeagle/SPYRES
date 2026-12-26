// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `T_tau` surface boundary in the structure rows (`#2225`,
//! `atm_option = 'T_tau'`): the outer cell's pressure and temperature rows
//! against central finite differences of the residual in the outer cell's
//! unknowns (the rows depend on that cell only), with `Pextra_factor` 1,
//! 2 and 120, every `T(tau)` relation, and with
//! `mlt_make_surface_no_mixing`; and a surface state the atmosphere cannot
//! serve (a negative surface luminosity) as a recoverable failure, which
//! the engine answers with a shorter step.
//!
//! The star is the toy's relaxed 1.5 Msun ZAMS model (`basic.net`, no
//! capture needed), with this star's microphysics.

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    Layout, LayoutBuilder, State, StructVar, VarClass,
};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_num::linear::BlockTridiagonal;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::Micro;
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::surface_solve::AtmMicro;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn toy() -> (State, StarConfig, Micro) {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    (start, cfg, micro)
}

fn layout(phys: &StarStructure) -> Layout {
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(phys, &mut lb).expect("declare");
    lb.build(|n| n)
}

/// `f`, and with `jac` the Jacobian, of `trial`'s rows over all zones.
fn eval(
    phys: &StarStructure,
    micro: &Micro,
    start: &State,
    trial: &State,
    jac: Option<&mut BlockTridiagonal>,
) -> Result<Vec<f64>, spyres_next_engine::error::SolveError> {
    let layout = layout(phys);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let mut x = vec![0.0; nz * nb];
    layout.gather(trial, &mut x).expect("gather");
    let (d, _) = micro.evaluate(trial).expect("microphysics");
    let history = vec![x.clone()];
    let stage = StageCoefficients::backward_euler();
    let products = StepProducts::default();
    let ctx = AssemblyCtx {
        layout: &layout,
        start,
        trial,
        derived: &d,
        stage: &stage,
        history: &history,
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
    RowContributor::<Exact>::residual(
        phys,
        &ctx,
        &x,
        &mut f,
        &mut scratch,
        &mut w,
    )?;
    if let Some(j) = jac {
        RowContributor::<Exact>::jacobian(
            phys,
            &ctx,
            &x,
            j,
            &mut scratch,
            &mut w,
        )?;
    }
    Ok(f)
}

fn prepared(surface: Surface) -> (StarStructure, State, State, Micro) {
    let (start, cfg, micro) = toy();
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.surface = surface;
    if let Surface::TTau(t) = surface {
        if t.opacity != TTauOpacity::Fixed {
            phys.atm_micro = Some(AtmMicro::new(
                micro.eos.fast().cloned().expect("fast EOS"),
                micro.kap.clone(),
            ));
        }
    }
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    let mut trial = start.clone();
    // Off the start, so the time terms are not zero.
    for k in 0..trial.n_zones() {
        trial.ln_t[k] += 1e-3;
        trial.ln_rho[k] -= 2e-3;
    }
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        &start,
        &trial,
        &StepProducts::default(),
        trial.dt,
        &mut w,
    )
    .expect("prepare_structure");
    (phys, start, trial, micro)
}

fn t_tau(
    relation: TTauRelation,
    pextra_factor: f64,
    no_mixing: bool,
) -> Surface {
    Surface::TTau(TTau {
        relation,
        opacity: TTauOpacity::Fixed,
        pextra_factor,
        tau_factor: 1.0,
        surface_no_mixing: no_mixing,
    })
}

/// The outer cell's pressure and temperature rows: the analytic partials
/// in its own unknowns against central differences.
fn check_partials(surface: Surface) {
    check_partials_to(surface, 1e-5);
}

/// [`check_partials`] to relative tolerance `tol`.
fn check_partials_to(surface: Surface, tol: f64) {
    check_partials_with_step(surface, tol, 1e-6);
}

/// [`check_partials_to`] with central differences of relative step
/// `step`.
fn check_partials_with_step(surface: Surface, tol: f64, step: f64) {
    let (phys, start, trial, micro) = prepared(surface);
    let layout = layout(&phys);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let mut jac = BlockTridiagonal::zeros(nz, nb);
    let f0 = eval(&phys, &micro, &start, &trial, Some(&mut jac)).expect("rows");
    let off = |v| layout.offset(VarClass::Structure(v)).expect("unknown");
    let rows = [off(StructVar::LnRho), off(StructVar::LnT)];
    let mut x = vec![0.0; nz * nb];
    layout.gather(&trial, &mut x).expect("gather");
    let mut checked = 0;
    for v in [
        StructVar::LnRho,
        StructVar::LnT,
        StructVar::LnR,
        StructVar::Lum,
    ] {
        let j = off(v);
        let h = step * x[j].abs().max(1.0);
        let at = |s: f64| {
            let mut xs = x.clone();
            xs[j] += s * h;
            let mut t = trial.clone();
            layout.scatter(&xs, &mut t).expect("scatter");
            eval(&phys, &micro, &start, &t, None).expect("rows")
        };
        let (fp, fm) = (at(1.0), at(-1.0));
        for &i in &rows {
            let fd = (fp[i] - fm[i]) / (2.0 * h);
            let an = jac.diag[j * nb + i];
            let scale =
                an.abs().max(fd.abs()).max(1e-12 * f0[i].abs().max(1.0) / h);
            assert!(
                (an - fd).abs() <= tol * scale,
                "{surface:?}: row {i}, unknown {v:?}: analytic {an:e}, finite difference {fd:e}"
            );
            if an != 0.0 {
                checked += 1;
            }
        }
    }
    // Both rows depend on every one of the four unknowns.
    assert_eq!(
        checked, 8,
        "{surface:?}: zero partials where none were expected"
    );
}

#[test]
fn the_t_tau_rows_match_finite_differences_for_pextra_1_2_and_120() {
    for pf in [1.0, 2.0, 120.0] {
        check_partials(t_tau(TTauRelation::Eddington, pf, false));
    }
}

#[test]
fn the_t_tau_rows_match_finite_differences_for_every_relation_and_a_radiative_surface_face(
) {
    for rel in [
        TTauRelation::SolarHopf,
        TTauRelation::KrishnaSwamy,
        TTauRelation::TrampedachSolar,
    ] {
        check_partials(t_tau(rel, 1.0, false));
    }
    check_partials(t_tau(TTauRelation::Eddington, 1.0, true));
}

#[test]
fn the_t_tau_rows_differ_from_the_grey_rows_and_leave_the_other_zones_alone() {
    let (pg, start, trial, micro) = prepared(Surface::Grey);
    let (pt, ..) = prepared(t_tau(TTauRelation::Eddington, 1.0, false));
    let fg = eval(&pg, &micro, &start, &trial, None).expect("grey rows");
    let ft = eval(&pt, &micro, &start, &trial, None).expect("T_tau rows");
    let nb = layout(&pg).block_size();
    assert_ne!(fg[..nb], ft[..nb], "the surface rows did not change");
    assert_eq!(fg[nb..], ft[nb..], "rows below the surface changed");
}

#[test]
fn a_surface_state_the_atmosphere_cannot_serve_is_a_recoverable_failure() {
    let (phys, start, mut trial, micro) =
        prepared(t_tau(TTauRelation::Eddington, 1.0, false));
    trial.lum[0] = -trial.lum[0].abs();
    let e = eval(&phys, &micro, &start, &trial, None)
        .expect_err("a negative surface luminosity was accepted");
    assert!(e.is_recoverable(), "{e}");
    assert!(e.to_string().contains("atmosphere"), "{e}");
}

fn with_opacity(opacity: TTauOpacity, relation: TTauRelation) -> Surface {
    Surface::TTau(TTau {
        relation,
        opacity,
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    })
}

#[test]
fn the_iterated_atmosphere_rows_match_finite_differences() {
    // A tight tolerance, so the converged opacity is smooth in the
    // unknowns at the finite-difference step.
    let o = TTauOpacity::Iterated {
        errtol: 1e-13,
        max_iters: 400,
    };
    for rel in [TTauRelation::Eddington, TTauRelation::KrishnaSwamy] {
        check_partials(with_opacity(o, rel));
    }
}

#[test]
fn the_varying_atmosphere_rows_match_finite_differences() {
    // Its own partials are central differences in ln Teff (step 1e-4),
    // integrated to 1e-11: they agree with differences of the rows to
    // about 1e-11 / 1e-4.
    let o = TTauOpacity::Varying {
        errtol: 1e-11,
        max_steps: 20_000,
    };
    check_partials_to(with_opacity(o, TTauRelation::Eddington), 1e-4);
}

#[test]
fn an_atmosphere_that_does_not_converge_is_a_recoverable_failure() {
    // One iteration cannot reach the tolerance.
    let o = TTauOpacity::Iterated {
        errtol: 1e-14,
        max_iters: 1,
    };
    let (phys, start, trial, micro) =
        prepared(with_opacity(o, TTauRelation::Eddington));
    let e = eval(&phys, &micro, &start, &trial, None)
        .expect_err("an unconverged atmosphere was accepted");
    assert!(e.is_recoverable(), "{e}");
    assert!(e.to_string().contains("atmosphere"), "{e}");
}

/// `surface` with MESA's `tau_factor` set.
fn at_tau_factor(surface: Surface, tau_factor: f64) -> Surface {
    match surface {
        Surface::TTau(t) => Surface::TTau(TTau { tau_factor, ..t }),
        Surface::Grey => Surface::Grey,
    }
}

#[test]
fn a_deeper_surface_face_moves_the_boundary_and_its_rows_match_finite_differences(
) {
    let base = t_tau(TTauRelation::Eddington, 1.0, false);
    let (p1, start, trial, micro) = prepared(base);
    let (p100, ..) = prepared(at_tau_factor(base, 100.0));
    let f1 = eval(&p1, &micro, &start, &trial, None).expect("tau_factor 1");
    let f100 =
        eval(&p100, &micro, &start, &trial, None).expect("tau_factor 100");
    let nb = layout(&p1).block_size();
    assert_ne!(f1[..nb], f100[..nb], "tau_factor did not reach the rows");
    assert_eq!(f1[nb..], f100[nb..], "rows below the surface changed");
    // Deep in the atmosphere the pressure row's luminosity partial is
    // small against its value, and a relative step of 1e-6 leaves it at
    // round-off (a step of 1e-8 fails at tau_factor 30): the step here is
    // 1e-4, the tolerance the same.
    for tf in [30.0, 300.0] {
        check_partials_with_step(at_tau_factor(base, tf), 1e-5, 1e-4);
    }
    let iterated = with_opacity(
        TTauOpacity::Iterated {
            errtol: 1e-13,
            max_iters: 400,
        },
        TTauRelation::Eddington,
    );
    check_partials_with_step(at_tau_factor(iterated, 100.0), 1e-5, 1e-4);
}
