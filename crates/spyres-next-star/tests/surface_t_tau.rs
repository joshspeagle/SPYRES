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
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::consts::YEAR;
use spyres_next_star::physics::{StarStructure, StructureScratch};
use spyres_next_star::run::Micro;
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::surface_solve::AtmMicro;
use spyres_next_star::surface_table::{
    blend, teff_of, AtmTableError, AtmTableName, AtmTableSource, TableAtm,
    TableGrid, TableValues,
};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use std::sync::Arc;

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
    prepared_with(surface, None)
}

fn prepared_with(
    surface: Surface,
    tables: Option<Arc<dyn AtmTableSource>>,
) -> (StarStructure, State, State, Micro) {
    let (start, cfg, micro) = toy();
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.surface = surface;
    phys.atm_tables = tables;
    if let Some(t) = surface.t_tau() {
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
        tau_base: relation.tau_base(),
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
    check_partials_of(prepared(surface), &format!("{surface:?}"), tol, step);
}

/// [`check_partials_with_step`] for a prepared structure, named `what`.
fn check_partials_of(
    (phys, start, trial, micro): (StarStructure, State, State, Micro),
    what: &str,
    tol: f64,
    step: f64,
) {
    let surface = what;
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
        tau_base: relation.tau_base(),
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
        other => other,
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

/// A smooth stand-in for a model-atmosphere table, with exact derivatives:
/// `Pgas = 1e4 (1 + Z) (Teff / 5000)^-2 10^(0.8 (log g - 4))` and
/// `T = Teff (1 + 0.01 (log g - 4))`.
#[derive(Debug)]
struct MockTables(TableGrid);

impl AtmTableSource for MockTables {
    fn grid(&self, _: AtmTableName) -> Result<&TableGrid, AtmTableError> {
        Ok(&self.0)
    }

    fn values(
        &self,
        _: AtmTableName,
        z: f64,
        logg: f64,
        teff: f64,
    ) -> Result<TableValues, AtmTableError> {
        let x = teff / 5000.0;
        let pgas = 1e4 * (1.0 + z) / (x * x)
            * Exact::exp(0.8 * (logg - 4.0) * std::f64::consts::LN_10);
        let k = 1.0 + 0.01 * (logg - 4.0);
        Ok(TableValues {
            pgas,
            dpgas_dteff: -2.0 * pgas / teff,
            dpgas_dlogg: 0.8 * std::f64::consts::LN_10 * pgas,
            t: teff * k,
            dt_dteff: k,
            dt_dlogg: 0.01 * teff,
        })
    }
}

/// The toy star's surface `(log10 Teff, log10 g)`.
fn toy_surface() -> (f64, f64) {
    let (_, _, trial, _) = prepared(Surface::Grey);
    let m: f64 = trial.dm.iter().sum::<f64>() + trial.inner.m;
    let r = Exact::exp(trial.ln_r[0]);
    let g = spyres_next_star::consts::G * m / (r * r);
    (Exact::log10(teff_of(trial.lum[0], r)), Exact::log10(g))
}

/// A grid that puts the toy's surface `d_hot` below the hot edge in
/// `log Teff` and `d_g` below the high-gravity edge in `log g`.
fn grid_at(d_hot: f64, d_g: f64) -> TableGrid {
    let (lt, lg) = toy_surface();
    let hi = lg + d_g;
    let logg: Vec<f64> =
        (0..6).rev().map(|i| hi - 1.1 * f64::from(i)).collect();
    TableGrid {
        teff_bound: vec![Exact::pow(10.0, lt + d_hot); logg.len()],
        teff_min: Exact::pow(10.0, lt - 0.5),
        logg,
    }
}

fn table(opacity: TTauOpacity) -> Surface {
    table_with(opacity, true)
}

/// The photosphere table with the Eddington `T_tau` settings, blended
/// with that atmosphere off the table (`off_table_t_tau`) or without one.
fn table_with(opacity: TTauOpacity, off_table_t_tau: bool) -> Surface {
    Surface::Table(TableAtm {
        table: AtmTableName::Photosphere,
        off_table: TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity,
            pextra_factor: 1.0,
            tau_factor: 1.0,
            surface_no_mixing: false,
        },
        off_table_t_tau,
    })
}

#[test]
fn the_table_rows_match_finite_differences_inside_the_table_in_its_margins_and_at_a_corner(
) {
    let iterated = TTauOpacity::Iterated {
        errtol: 1e-13,
        max_iters: 400,
    };
    // At the corner the blend weight is the radial distance across margins
    // of 0.01 dex: a relative step of 1e-6 (2.5e-5 in ln R) leaves a
    // truncation error near 2e-5 there, gone at 1e-7 and 1e-8.
    for (d_hot, d_g, label) in [
        (0.3, 0.7, "inside"),
        (0.005, 0.7, "hot margin"),
        (0.3, 0.004, "high-gravity margin"),
        (0.006, 0.006, "corner"),
    ] {
        for opacity in [TTauOpacity::Fixed, iterated] {
            let src: Arc<dyn AtmTableSource> =
                Arc::new(MockTables(grid_at(d_hot, d_g)));
            let s = table(opacity);
            check_partials_of(
                prepared_with(s, Some(src)),
                &format!("{label} {opacity:?}"),
                1e-5,
                1e-7,
            );
        }
    }
}

#[test]
fn off_the_table_the_rows_are_the_t_tau_rows() {
    let t_tau = Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::Fixed,
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    });
    // Hotter than the table's hot edge.
    let src: Arc<dyn AtmTableSource> = Arc::new(MockTables(grid_at(-0.1, 0.7)));
    let (pt, start, trial, micro) = prepared(t_tau);
    let (pb, ..) = prepared_with(table(TTauOpacity::Fixed), Some(src));
    let ft = eval(&pt, &micro, &start, &trial, None).expect("T_tau rows");
    let fb = eval(&pb, &micro, &start, &trial, None).expect("table rows");
    assert_eq!(ft, fb);
}

#[test]
fn a_table_boundary_without_tables_is_a_recoverable_failure() {
    let (phys, start, trial, micro) =
        prepared_with(table(TTauOpacity::Fixed), None);
    let e = eval(&phys, &micro, &start, &trial, None)
        .expect_err("a table boundary without tables was accepted");
    assert!(e.is_recoverable(), "{e}");
    assert!(e.to_string().contains("atmosphere"), "{e}");
}

#[test]
fn without_an_off_table_atmosphere_a_state_in_the_margin_fails_naming_the_table_and_inside_nothing_changes(
) {
    // In the hot margin: alfa > 0 needs the T_tau part.
    let margin: Arc<dyn AtmTableSource> =
        Arc::new(MockTables(grid_at(0.005, 0.7)));
    let (phys, start, trial, micro) =
        prepared_with(table_with(TTauOpacity::Fixed, false), Some(margin));
    let e = eval(&phys, &micro, &start, &trial, None)
        .expect_err("a state in the margin without an off-table choice");
    assert!(e.is_recoverable(), "{e}");
    let m = e.to_string();
    assert!(
        m.contains("'photosphere'") && m.contains("off the table"),
        "{m}"
    );
    // Inside the table the off-table choice is never read.
    let inside = || -> Arc<dyn AtmTableSource> {
        Arc::new(MockTables(grid_at(0.3, 0.7)))
    };
    let (pa, start, trial, micro) =
        prepared_with(table_with(TTauOpacity::Fixed, false), Some(inside()));
    let (pb, ..) =
        prepared_with(table_with(TTauOpacity::Fixed, true), Some(inside()));
    let fa = eval(&pa, &micro, &start, &trial, None).expect("no off-table");
    let fb = eval(&pb, &micro, &start, &trial, None).expect("T_tau off-table");
    assert_eq!(fa, fb);
}

/// `table` with the `T_tau` atmosphere of `relation` off the table.
fn table_of(table: AtmTableName, relation: TTauRelation) -> Surface {
    Surface::Table(TableAtm {
        table,
        off_table: TTau {
            relation,
            tau_base: relation.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 1.0,
            tau_factor: 1.0,
            surface_no_mixing: false,
        },
        off_table_t_tau: true,
    })
}

#[test]
fn wholly_off_a_table_the_rows_and_tau_base_are_the_relations_and_in_its_margin_tau_base_is_the_tables(
) {
    // MESA's switch of `s% tau_base` (`star/private/atm_support.f90:530-566`).
    // Hotter than the hot edge (beta = 0), and in the hot margin (beta > 0).
    let off = || -> Arc<dyn AtmTableSource> {
        Arc::new(MockTables(grid_at(-0.1, 0.7)))
    };
    let margin = || -> Arc<dyn AtmTableSource> {
        Arc::new(MockTables(grid_at(0.005, 0.7)))
    };
    for (table, relation, differ) in [
        (AtmTableName::Tau100, TTauRelation::Eddington, true),
        (AtmTableName::WdTau25, TTauRelation::Eddington, true),
        (AtmTableName::Photosphere, TTauRelation::KrishnaSwamy, true),
        (AtmTableName::Photosphere, TTauRelation::Eddington, false),
    ] {
        let label = format!("{table:?} {relation:?}");
        let s = table_of(table, relation);
        let Surface::Table(TableAtm { off_table, .. }) = s else {
            panic!("a table surface");
        };
        let (of_table, of_relation) = (table.tau_base(), relation.tau_base());
        assert_eq!(of_table.to_bits() != of_relation.to_bits(), differ);
        let (plain, start, trial, micro) = prepared(Surface::TTau(off_table));
        let want = eval(&plain, &micro, &start, &trial, None).expect("T_tau");
        let (phys, ..) = prepared_with(s, Some(off()));
        let got = eval(&phys, &micro, &start, &trial, None)
            .unwrap_or_else(|e| panic!("{label} off the table: {e}"));
        assert_eq!(got, want, "{label}");
        let base = phys.tau_base().expect("an evaluated atmosphere");
        assert_eq!(base.to_bits(), of_relation.to_bits(), "{label}");
        // In the margin MESA keeps the table's tau_base.
        let (phys, start, trial, micro) = prepared_with(s, Some(margin()));
        eval(&phys, &micro, &start, &trial, None)
            .unwrap_or_else(|e| panic!("{label} in the margin: {e}"));
        let base = phys.tau_base().expect("an evaluated atmosphere");
        assert_eq!(base.to_bits(), of_table.to_bits(), "{label} margin");
    }
}

type StarEngine =
    spyres_next_engine::Engine<Exact, spyres_next_star::StarRecipe, NoExtras>;

/// The toy's ZAMS model under `surface` with the mock tables of `grid`,
/// set for one step of `dt_yr`.
fn table_engine(surface: Surface, grid: TableGrid, dt_yr: f64) -> StarEngine {
    let (mut start, mut cfg, micro) = toy();
    start.dt = dt_yr * YEAR;
    cfg.surface = surface;
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    comps.physics.atm_tables = Some(Arc::new(MockTables(grid)));
    let species = spyres_next_micro::nuclides(
        &spyres_next_micro::species_of_net(&cfg.net_name).expect("species"),
    );
    let mut e = spyres_next_engine::Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    e
}

/// The surface `(log10 Teff, log10 g)` of `s`.
fn surface_of(s: &State) -> (f64, f64) {
    let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    let r = Exact::exp(s.ln_r[0]);
    let g = spyres_next_star::consts::G * m / (r * r);
    (Exact::log10(teff_of(s.lum[0], r)), Exact::log10(g))
}

/// One step: its Newton iterations and the accepted state, with no retry.
fn one_step(e: &mut StarEngine, what: &str) -> (u64, State) {
    let dt = e.state().dt;
    let before = e.work().iterations;
    match e.step().unwrap_or_else(|err| panic!("{what}: {err}")) {
        spyres_next_engine::StepOutcome::Accepted { dt: taken, .. } => {
            assert_eq!(taken, dt, "{what}: the step was cut");
        }
        spyres_next_engine::StepOutcome::Terminated { reason } => {
            panic!("{what}: terminated: {reason}")
        }
    }
    assert_eq!(e.retries().total(), 0, "{what}: retried");
    (e.work().iterations - before, e.state().clone())
}

#[test]
fn newton_converges_when_the_surface_crosses_a_margin_edge_between_iterations()
{
    let dt_yr = 5e5;
    let iterated = TTauOpacity::Iterated {
        errtol: 1e-13,
        max_iters: 400,
    };
    for opacity in [TTauOpacity::Fixed, iterated] {
        // A first step inside the table, far from its edges, relaxes the
        // toy's surface to the mock table; the second is the reference.
        let far = grid_at(0.3, 0.7);
        let mut e = table_engine(table(opacity), far.clone(), dt_yr);
        let _ = one_step(&mut e, &format!("relax {opacity:?}"));
        let snap = e.snapshot();
        let (lt0, lg0) = surface_of(e.state());
        let (n_far, end) = one_step(&mut e, &format!("inside {opacity:?}"));
        let (lt1, lg1) = surface_of(&end);
        assert!(lt1 != lt0 && lg1 != lg0, "the surface did not move");
        // The inner edge of a margin the second step moves towards lies
        // halfway along it (`grid_at` measures from the toy's own
        // surface): the start is inside the table, and the table's
        // solution lies in the margin, where it no longer solves the
        // blended rows, so Newton's iterates cross the kink in the blend
        // weight. The hot edge (log Teff_max - 0.01; MESA's cool edge has
        // no margin), and the high-gravity edge (log g_max - 0.01) or the
        // low-gravity one (log g_min + 0.5, `grid_at`'s log g_min being
        // its top node less 5.5), whichever the step moves towards.
        let (ltt, lgt) = toy_surface();
        assert!(lt1 > lt0, "the step moves away from the hot margin");
        let mid_t = 0.5 * (lt0 + lt1) - ltt;
        let mid_g = 0.5 * (lg0 + lg1) - lgt;
        let gravity = if lg1 > lg0 {
            ("high-gravity", grid_at(0.3, 0.01 + mid_g))
        } else {
            ("low-gravity", grid_at(0.3, 5.0 + mid_g))
        };
        for (label, grid) in [("hot", grid_at(0.01 + mid_t, 0.7)), gravity] {
            let what = format!("{label} margin {opacity:?}");
            let a0 = blend(&grid, lt0, lg0).alfa;
            let mut e = table_engine(table(opacity), grid.clone(), dt_yr);
            e.restore(&snap).expect("restore");
            let (n, end) = one_step(&mut e, &what);
            let (lt, lg) = surface_of(&end);
            let a1 = blend(&grid, lt, lg).alfa;
            assert!(
                a0 == 0.0 && a1 > 0.0,
                "{what}: did not cross the edge (alfa {a0:e} -> {a1:e})"
            );
            assert!(
                n <= n_far + 2,
                "{what}: {n} Newton iterations against {n_far} inside"
            );
        }
    }
}

#[test]
fn iterated_atmosphere_with_double_cgrav_matches_double_mass() {
    let (start, _cfg, micro) = toy();
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let atm_micro = AtmMicro::new(
        micro.eos.fast().cloned().expect("fast EOS"),
        micro.kap.clone(),
    );
    let s = TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::iterated(1e-7, 50),
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    };
    let ns = start.x.n_species();
    let xa: Vec<f64> = (0..ns).map(|i| start.x.get(i, 0)).collect();
    let cell = spyres_next_star::surface_solve::OuterCell {
        xa: &xa,
        ln_rho: start.ln_rho[0],
        ln_t: start.ln_t[0],
        kap_start: d0.kap.kap.val[0],
    };
    let mass = start.inner.m + start.dm.iter().sum::<f64>();
    let g0 = spyres_next_star::consts::G;
    let pt_2g = spyres_next_star::surface_solve::iterated(
        &atm_micro,
        &s,
        s.tau_base,
        (spyres_next_star::surface::ITERATED_ERRTOL_MAX, 50),
        start.lum[0],
        (start.ln_r[0], 1.0),
        (mass, 2.0 * g0),
        &cell,
    )
    .expect("iterated with 2*G");
    let pt_2m = spyres_next_star::surface_solve::iterated(
        &atm_micro,
        &s,
        s.tau_base,
        (spyres_next_star::surface::ITERATED_ERRTOL_MAX, 50),
        start.lum[0],
        (start.ln_r[0], 1.0),
        (2.0 * mass, g0),
        &cell,
    )
    .expect("iterated with 2*M");
    for i in 0..3 {
        assert!(
            (pt_2g.ln_t[i] - pt_2m.ln_t[i]).abs()
                <= 1e-13 * pt_2m.ln_t[i].abs().max(1.0),
            "ln_t[{i}]: 2G={} vs 2M={}",
            pt_2g.ln_t[i],
            pt_2m.ln_t[i]
        );
        assert!(
            (pt_2g.ln_p[i] - pt_2m.ln_p[i]).abs()
                <= 1e-13 * pt_2m.ln_p[i].abs().max(1.0),
            "ln_p[{i}]: 2G={} vs 2M={}",
            pt_2g.ln_p[i],
            pt_2m.ln_p[i]
        );
    }
}
