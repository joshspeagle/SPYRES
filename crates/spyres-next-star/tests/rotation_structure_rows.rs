// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation in the structure (`#2225`, rotation slice S1b): the held
//! `fp_rot` on gravity and the held `ft_rot / fp_rot` on the radiative
//! gradient.
//!
//! MESA multiplies `expected_HSE_grav_term` by `fp_rot`
//! (`star/private/hydro_momentum.f90:351-352`, under
//! `use_gravity_rotation_correction`); the temperature row reads the same
//! term (`eval_dlnPdm_qhse`, `hydro_temperature.f90:409`). The outer
//! boundary takes none: its half-cell term `dP0` (`hydro_eqns.f90:860`)
//! and the atmosphere (no `fp_rot` in `atm/`) use plain gravity. And
//! `do1_mlt_2` multiplies `gradr` by `ft_rot / fp_rot`
//! (`turb_info.f90:125-134`, under `mlt_use_rotation_correction`) at every
//! face it evaluates. Both are formed on the try's state and held through
//! the solve (`solver_support.f90:832`).
//!
//! The readers of the corrected `gradr` and where each is checked:
//!
//! * the rows (temperature row at faces `k >= 1`), the rows' faces as the
//!   mixing and the convective speeds read them (`row_faces`), and the
//!   surface face of a `T_tau` atmosphere (MESA's `k = 1`, the outer cell's
//!   temperature row): `the_gradr_factor_moves_only_the_temperature_rows...`;
//! * the mixing classes and the latch (`make_gradr_sticky_in_solver_iters`
//!   records the classes of the rows' faces):
//!   `the_latch_records_the_classes_of_the_corrected_faces`;
//! * the mixing's face profile: `the_mixing_faces_take_the_factor...`;
//! * the Ledoux branch, semiconvection and thermohaline, against the frozen
//!   routines fed the corrected `gradr`, and the Schwarzschild, Cox and
//!   `no_mixing` branches: `every_kernel_branch_reads_the_corrected_gradr`;
//! * predictive mixing takes the same per-face factor through
//!   `LabTrial::with_gradr_factor` into `face_mixing`; it has no test of
//!   its own here.
//!
//! The values of `fp` and `ft` themselves are the frozen engine's bit for
//! bit (`rotation_info_oracle.rs`).
#![allow(clippy::float_cmp)]

use std::collections::BTreeSet;

use spyres_const::{MixingType, CRAD, STANDARD_CGRAV};
use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Layout, LayoutBuilder, State};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_num::{CostCounters, Exact, Plain, Real};
use spyres_next_star::consts::{A_RAD, C_LIGHT, FOUR_PI, G, YEAR};
use spyres_next_star::mixing::face_profile_steps;
use spyres_next_star::mlt::{
    mlt_criterion, no_mixing, Convection, Criterion, FaceIn, LedouxMlt,
    MixClass, MltOption, Semiconvection,
};
use spyres_next_star::physics::{face_masses, StarStructure, StructureScratch};
use spyres_next_star::rotation::{
    gradr_factors, HeldRotation, RotationControls, RotationInfo,
    StructureRotation,
};
use spyres_next_star::run::Micro;
use spyres_next_star::sticky::GradrSticky;
use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use spyres_turb::semiconvection::{
    set_semiconvection, SemiconvectionInputs, SemiconvectionOption,
    SemiconvectionParams,
};
use spyres_turb::thermohaline::{
    set_thermohaline, DrivingSpecies, ThermohalineInputs, ThermohalineOption,
    ThermohalineParams,
};

/// Rotation with the gravity correction `gravity` and the radiative
/// gradient correction `mlt`.
fn rot(gravity: bool, mlt: bool) -> StructureRotation {
    StructureRotation {
        gravity_correction: gravity,
        mlt_correction: mlt,
        ..StructureRotation::default()
    }
}

/// An Eddington `T_tau` atmosphere with a fixed opacity.
fn t_tau() -> Surface {
    Surface::TTau(TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::Fixed,
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    })
}

/// The toy star's start and a perturbed trial.
fn states() -> (State, State) {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let mut trial = start.clone();
    for k in 0..trial.n_zones() {
        trial.ln_t[k] += 1e-3;
        trial.ln_rho[k] -= 2e-3;
        trial.ln_r[k] += 1e-4;
    }
    (start, trial)
}

/// `j_rot = a (1 + k / nz) sqrt(G m r) / 2` per face `k` of `s` (cm^2
/// s^-1): `w` rising inwards to about twice its surface value.
fn j_of(s: &State, a: f64) -> Vec<f64> {
    let m = face_masses(&s.dm);
    let nz = s.n_zones();
    (0..nz)
        .map(|k| {
            let ak = a * (1.0 + k as f64 / nz as f64) / 2.0;
            ak * (G * m[k] * s.ln_r[k].exp()).sqrt()
        })
        .collect()
}

/// What a structure is evaluated with.
#[derive(Clone, Copy)]
struct Setup {
    rotation: Option<StructureRotation>,
    surface: Surface,
    /// `make_gradr_sticky_in_solver_iters`.
    sticky: bool,
    /// Newton evaluations (each `prepare_iterate` and `residual`).
    evals: usize,
}

impl Setup {
    fn of(rotation: Option<StructureRotation>) -> Self {
        Self {
            rotation,
            surface: Surface::Grey,
            sticky: false,
            evals: 1,
        }
    }
}

/// The last residual, the block size, the rows' faces from face 1 (bits
/// of `grad_rad` and the class) and the latched faces.
struct Out {
    f: Vec<f64>,
    nb: usize,
    faces: Vec<(u64, MixClass)>,
    latched: BTreeSet<usize>,
}

/// The structure of `setup` on `trial` (from `start`), with `j_rot` `j.0`
/// on the start and `j.1` on the trial, after a first preparation on the
/// trial carrying `pre` (an earlier try), if given.
fn run(
    setup: Setup,
    start: &State,
    trial: &State,
    j: (Option<&[f64]>, Option<&[f64]>),
    pre: Option<&[f64]>,
) -> Result<Out, String> {
    let (mut start, mut trial) = (start.clone(), trial.clone());
    start.j_rot = j.0.map(<[f64]>::to_vec);
    trial.j_rot = j.1.map(<[f64]>::to_vec);
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.rotation = setup.rotation;
    phys.surface = setup.surface;
    if setup.sticky {
        phys.sticky = GradrSticky::new(true, 1e20);
    }
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    let products = StepProducts::default();
    if let Some(jp) = pre {
        let mut earlier = trial.clone();
        earlier.j_rot = Some(jp.to_vec());
        RowContributor::<Exact>::prepare_structure(
            &mut phys, &start, &earlier, &products, trial.dt, &mut w,
        )
        .map_err(|e| e.to_string())?;
        // A retry rolls back the abandoned try via `on_reject` before the
        // next try's first `prepare_structure` (`engine.rs::roll_back`).
        spyres_next_engine::Component::on_reject(&mut phys);
    }
    RowContributor::<Exact>::prepare_structure(
        &mut phys, &start, &trial, &products, trial.dt, &mut w,
    )
    .map_err(|e| e.to_string())?;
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
    let mut f = vec![0.0; nz * nb];
    for _ in 0..setup.evals {
        let mut scratch = StructureScratch::default();
        RowContributor::<Exact>::prepare_iterate(
            &phys,
            &ctx,
            &mut scratch,
            &mut w,
        )
        .expect("prepare_iterate");
        f.fill(0.0);
        RowContributor::<Exact>::residual(
            &phys,
            &ctx,
            &x,
            &mut f,
            &mut scratch,
            &mut w,
        )
        .expect("residual");
    }
    let faces = phys
        .row_faces::<Exact>(&trial, &d)
        .expect("row faces")
        .iter()
        .map(|(_, o, c)| (o.grad_rad.val().to_bits(), *c))
        .collect();
    let latched = (0..nz).filter(|&k| phys.sticky.is_latched(k)).collect();
    Ok(Out {
        f,
        nb,
        faces,
        latched,
    })
}

fn both(setup: Setup, s: &State, t: &State, j: Option<&[f64]>) -> Out {
    run(setup, s, t, (j, j), None).expect("structure")
}

/// The rotation information of `s` with `j`, formed independently of the
/// structure.
fn info(s: &State, j: &[f64]) -> RotationInfo {
    let r: Vec<f64> = s.ln_r.iter().map(|v| v.exp()).collect();
    let m = face_masses(&s.dm);
    RotationInfo::form::<Exact>(&r, &m, j, G, &RotationControls::default())
}

/// `ft / fp` per face of `s` with `j`, as the automatic differentiation
/// divides.
fn gfac(s: &State, j: &[f64]) -> Vec<f64> {
    let i = info(s, j);
    i.ft.iter().zip(&i.fp).map(|(t, p)| t * (1.0 / p)).collect()
}

/// `(zone, row)` of every residual entry that differs.
fn moved(a: &Out, b: &Out) -> BTreeSet<(usize, usize)> {
    (0..a.f.len())
        .filter(|&i| a.f[i] != b.f[i])
        .map(|i| (i / a.nb, i % a.nb))
        .collect()
}

#[test]
fn no_rotation_zero_j_and_corrections_off_leave_every_row_unchanged() {
    let (start, trial) = states();
    let zero = vec![0.0; trial.n_zones()];
    let j = j_of(&trial, 0.3);
    for surface in [Surface::Grey, t_tau()] {
        let with = |rotation| Setup {
            surface,
            ..Setup::of(rotation)
        };
        let off = both(with(None), &start, &trial, None);
        // j_rot = 0: fp = ft = 1 and ft * (1 / fp) = 1, rows to the bit.
        let z = both(with(Some(rot(true, true))), &start, &trial, Some(&zero));
        assert_eq!(z.f, off.f, "j_rot = 0");
        assert_eq!(z.faces, off.faces, "j_rot = 0, faces");
        let c = both(with(Some(rot(false, false))), &start, &trial, Some(&j));
        assert_eq!(c.f, off.f, "both corrections off");
        assert_eq!(c.faces, off.faces, "both corrections off, faces");
    }
}

#[test]
fn imposed_rotation_moves_only_the_momentum_and_temperature_rows_by_fp_minus_one(
) {
    let (start, trial) = states();
    let nz = trial.n_zones();
    let off = both(Setup::of(None), &start, &trial, None);
    let nb = off.nb;
    let mut per_a = Vec::new();
    for a in [0.3, 0.6] {
        let j = j_of(&trial, a);
        let i = info(&trial, &j);
        let (wlo, whi) = i.w[1..]
            .iter()
            .fold((f64::MAX, 0.0_f64), |(l, h), v| (l.min(*v), h.max(*v)));
        println!("a = {a}: w in [{wlo:.3}, {whi:.3}] over faces 1..{nz}");
        assert!(wlo > 0.0 && whi < 0.89, "w below the cap");
        let g =
            both(Setup::of(Some(rot(true, false))), &start, &trial, Some(&j));
        let m = moved(&g, &off);
        assert!(
            m.iter().all(|x| x.0 >= 1),
            "the outer boundary (MESA's k = 1 row) takes no fp"
        );
        // A zone's rows are (hydrostatic, temperature gradient, radius,
        // luminosity) in the layout's order.
        let rows: BTreeSet<usize> = m.iter().map(|x| x.1).collect();
        assert_eq!(rows.into_iter().collect::<Vec<_>>(), vec![0, 1]);
        per_a.push((g.f, i.fp));
    }
    // Linear in the held fp: the same multiple of (fp - 1) at both rates,
    // within rounding: of each difference f - f0 (a few ulp of the rows,
    // relative to the difference), and of fp and of gravity times fp (a
    // few ulp of fp, relative to fp - 1).
    let (f1, fp1) = &per_a[0];
    let (f2, fp2) = &per_a[1];
    let f0 = &off.f;
    let mut checked = 0;
    for k in 1..nz {
        for r in [0, 1] {
            let i = k * nb + r;
            let (d1, d2) = (f1[i] - f0[i], f2[i] - f0[i]);
            assert!(d1 != 0.0 && d2 != 0.0, "zone {k} row {r} moved at both");
            let (a, b) = (d1 / (fp1[k] - 1.0), d2 / (fp2[k] - 1.0));
            let rel_fp = |fp: f64| fp.abs() / (fp - 1.0).abs();
            let round = 8.0
                * f64::EPSILON
                * ((f0[i].abs() + d1.abs()) / d1.abs()
                    + (f0[i].abs() + d2.abs()) / d2.abs()
                    + rel_fp(fp1[k])
                    + rel_fp(fp2[k]));
            assert!(
                (a - b).abs() <= round * a.abs(),
                "zone {k} row {r}: {a:e} vs {b:e}"
            );
            checked += 1;
        }
    }
    println!("{checked} row values linear in fp");
    // The same under a `T_tau` atmosphere: its outer cell is untouched.
    let j = j_of(&trial, 0.6);
    let tt = |rotation| Setup {
        surface: t_tau(),
        ..Setup::of(rotation)
    };
    let off_t = both(tt(None), &start, &trial, None);
    let g_t = both(tt(Some(rot(true, false))), &start, &trial, Some(&j));
    assert!(
        moved(&g_t, &off_t).iter().all(|m| m.0 >= 1),
        "T_tau outer cell takes no fp"
    );
}

#[test]
fn the_gradr_factor_moves_only_the_temperature_rows_and_scales_every_row_face()
{
    let (start, trial) = states();
    let nz = trial.n_zones();
    let j = j_of(&trial, 0.6);
    let g = gfac(&trial, &j);
    assert!(g[1..].iter().all(|v| *v > 1.0), "ft > fp where w > 0");
    for (surface, outer) in [(Surface::Grey, false), (t_tau(), true)] {
        let with = |rotation| Setup {
            surface,
            ..Setup::of(rotation)
        };
        let off = both(with(None), &start, &trial, None);
        let on = both(with(Some(rot(false, true))), &start, &trial, Some(&j));
        let m = moved(&on, &off);
        let rows: BTreeSet<usize> = m.iter().map(|x| x.1).collect();
        assert_eq!(
            rows.into_iter().collect::<Vec<_>>(),
            vec![1],
            "temperature rows only"
        );
        // The outer cell's temperature row moves exactly when its surface
        // face goes through the mixing-length theory (`T_tau`).
        assert_eq!(m.contains(&(0, 1)), outer, "outer cell, T_tau {outer}");
        println!("{} temperature rows moved (T_tau {outer})", m.len());
        // Every row face: grad_rad times the face's factor, once, after
        // the whole formula (`gradr_ad*gradr_factor`).
        for k in 1..nz {
            let (b0, _) = off.faces[k - 1];
            let (b1, _) = on.faces[k - 1];
            assert_eq!(
                b1,
                (f64::from_bits(b0) * g[k]).to_bits(),
                "row face {k}"
            );
        }
        let changed = (1..nz)
            .filter(|&k| on.faces[k - 1].1 != off.faces[k - 1].1)
            .count();
        println!("faces whose class the factor changes: {changed}");
    }
    // The structure's held factor is the independent one.
    let held = HeldRotation::form::<Exact>(
        &rot(false, true),
        &trial.ln_r,
        &face_masses(&trial.dm),
        &j,
        G,
    )
    .expect("held")
    .gradr_factor()
    .expect("finite");
    assert_eq!(held, g);
}

#[test]
fn the_latch_records_the_classes_of_the_corrected_faces() {
    let (start, trial) = states();
    let nz = trial.n_zones();
    let j = j_of(&trial, 0.6);
    let none_of = |o: &Out| -> BTreeSet<usize> {
        (1..nz)
            .filter(|&k| o.faces[k - 1].1 == MixClass::None)
            .collect()
    };
    let mut sets = Vec::new();
    for rotation in [None, Some(rot(false, true))] {
        let jr = rotation.map(|_| j.as_slice());
        let free = both(Setup::of(rotation), &start, &trial, jr);
        // Latching starts at the fifth evaluation.
        let latched = both(
            Setup {
                sticky: true,
                evals: 5,
                ..Setup::of(rotation)
            },
            &start,
            &trial,
            jr,
        );
        let inner: BTreeSet<usize> = latched
            .latched
            .iter()
            .copied()
            .filter(|&k| k >= 1)
            .collect();
        assert_eq!(inner, none_of(&free), "rotation {}", rotation.is_some());
        sets.push(inner);
    }
    println!(
        "latched faces: {} without, {} with rotation",
        sets[0].len(),
        sets[1].len()
    );
    assert_ne!(sets[0], sets[1], "the factor changes which faces latch");
}

#[test]
fn the_mixing_faces_take_the_factor_formed_on_their_own_state() {
    let (_, trial) = states();
    let nz = trial.n_zones();
    let j = j_of(&trial, 0.6);
    let mut s = trial.clone();
    s.j_rot = Some(j.clone());
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d, _) = micro.evaluate(&s).expect("microphysics");
    let g =
        gradr_factors::<Exact>(Some(&rot(true, true)), &s).expect("factors");
    assert_eq!(g, gfac(&s, &j), "the mixing's factors");
    assert!(
        gradr_factors::<Exact>(Some(&rot(true, false)), &s)
            .expect("off")
            .is_empty(),
        "mlt_use_rotation_correction off"
    );
    let prof = |g: &[f64]| {
        face_profile_steps::<Exact>(&s, &d, cfg.conv, &[], Vec::new(), g)
            .expect("profile")
    };
    let (p0, p1) = (prof(&[]), prof(&g));
    for k in 1..nz {
        assert_eq!(
            p1[k].1.grad_rad.val().to_bits(),
            (p0[k].1.grad_rad.val() * g[k]).to_bits(),
            "mixing face {k}"
        );
    }
    // The mixing's state mismatches are refused.
    let e = gradr_factors::<Exact>(None, &s).unwrap_err();
    assert!(e.contains("no rotation"), "{e}");
    let e = gradr_factors::<Exact>(Some(&rot(true, true)), &trial).unwrap_err();
    assert!(e.contains("no j_rot"), "{e}");
}

type P = Plain<Exact>;

/// A face at `t` (K), `rho` (g cm^-3), `kap` (cm^2 g^-1) whose radiative
/// gradient without the factor is `gr`, with the factor `g`.
fn face(t: f64, rho: f64, kap: f64, gr: f64, g: f64) -> FaceIn<P> {
    let m = 3e33;
    let p = rho * 1.380_649e-16 * t / (0.6 * 1.660_539e-24)
        + A_RAD * t * t * t * t / 3.0;
    let lum = gr * 4.0 * FOUR_PI * A_RAD * C_LIGHT * G * m * t * t * t * t
        / (3.0 * kap * p);
    let c = P::new;
    FaceIn {
        t: c(t),
        rho: c(rho),
        p: c(p),
        kap: c(kap),
        cp: c(3e8),
        grad_ad: c(0.4),
        chi_rho: c(1.0),
        chi_t: c(1.0),
        m,
        r: c(1e11),
        lum: c(lum),
        gradr_factor: P::cst(g),
        starspot: None,
        thermo: None,
        cgrav: spyres_next_star::consts::G,
    }
}

fn conv(criterion: Criterion, option: MltOption) -> Convection {
    Convection {
        alpha: 1.8,
        criterion,
        schwarzschild_small_d_limit: None,
        henyey_y: spyres_next_star::mlt::HENYEY_Y,
        henyey_nu: spyres_next_star::mlt::HENYEY_NU,
        option,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    }
}

#[test]
fn every_kernel_branch_reads_the_corrected_gradr() {
    let g = 1.3;
    let (t, rho, kap) = (2e7, 30.0, 0.5);
    // Schwarzschild and Cox: radiative without the factor, convective with
    // it (0.36 x 1.3 = 0.468 > grad_ad = 0.4); `no_mixing` takes it too.
    for option in [MltOption::Henyey, MltOption::Cox] {
        let c = conv(Criterion::Schwarzschild, option);
        let (o1, c1) = mlt_criterion(&face(t, rho, kap, 0.36, 1.0), &c, 0.0);
        let (og, cg) = mlt_criterion(&face(t, rho, kap, 0.36, g), &c, 0.0);
        assert_eq!(og.grad_rad.val(), o1.grad_rad.val() * g, "{option:?}");
        assert_eq!(
            (c1, cg),
            (MixClass::None, MixClass::Convective),
            "{option:?}"
        );
        assert!(og.grad_t.val() < og.grad_rad.val(), "{option:?} mixes");
    }
    let (n1, _) = no_mixing(&face(t, rho, kap, 0.36, 1.0));
    let (ng, _) = no_mixing(&face(t, rho, kap, 0.36, g));
    assert_eq!(
        ng.grad_t.val(),
        n1.grad_t.val() * g,
        "no_mixing: gradT = gradr"
    );
    // Ledoux: the frozen routines fed the corrected gradr give our D,
    // gradT and v_c to the bit. Semiconvective: grad_ad < gradr < grad_L.
    let pr = (1.0 / 3.0) * (spyres_math::pow4(t) * CRAD);
    for (alpha_sc, glc) in [(0.1, 0.1), (1.0, 0.2)] {
        let led = LedouxMlt {
            alpha_semiconvection: alpha_sc,
            semiconvection: Semiconvection::Langer85,
            thermohaline_coeff: 0.0,
            thermohaline: spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
            remove_small_d_limit: 1e-6,
        };
        let f = face(t, rho, kap, 0.45 / g, g);
        let c = conv(Criterion::Ledoux(led), MltOption::Henyey);
        let (o, class) = mlt_criterion(&f, &c, glc);
        assert_eq!(class, MixClass::Semiconvective);
        let pv = f.p.val();
        let z = set_semiconvection(
            &SemiconvectionParams {
                option: SemiconvectionOption::Langer85,
                alpha_semiconvection: alpha_sc,
                cgrav: STANDARD_CGRAV,
                gradl_composition_term: glc,
                m: f.m,
            },
            &SemiconvectionInputs {
                l: f.lum.val(),
                lambda: 1.8 * o.h_p.val(),
                t,
                p: pv,
                pr,
                beta: (pv - pr) * (1.0 / pv),
                opacity: kap,
                rho,
                cp: 3e8,
                gradr: o.grad_rad.val(),
                grada: 0.4,
                gradl: 0.4 + glc,
            },
        )
        .expect("frozen");
        assert_eq!(z.mixing_type, MixingType::SemiconvectiveMixing);
        assert_eq!(
            [o.d_mix, o.grad_t, o.v_c].map(|v| v.val().to_bits()),
            [z.d, z.grad_t, z.conv_vel].map(f64::to_bits),
            "semiconvection alpha_sc {alpha_sc}"
        );
    }
    // Thermohaline: Ledoux-stable with a negative composition term.
    let led = LedouxMlt {
        alpha_semiconvection: 0.0,
        semiconvection: Semiconvection::GradTIsGradr,
        thermohaline_coeff: 2.0,
        thermohaline: spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
        remove_small_d_limit: 1e-6,
    };
    let glc = -0.02;
    let f = face(t, rho, kap, 0.3 / g, g);
    let c = conv(Criterion::Ledoux(led), MltOption::Henyey);
    let (o, class) = mlt_criterion(&f, &c, glc);
    assert_eq!(class, MixClass::Thermohaline);
    let z = set_thermohaline(
        &ThermohalineParams {
            option: ThermohalineOption::Kippenhahn,
            gradl_composition_term: glc,
            xh1: 0.7,
            thermohaline_coeff: 2.0,
            species: DrivingSpecies::new(2.0, 3.0),
        },
        &ThermohalineInputs {
            lambda: 1.8 * o.h_p.val(),
            grada: 0.4,
            gradr: o.grad_rad.val(),
            t,
            opacity: kap,
            rho,
            cp: 3e8,
        },
    )
    .expect("frozen");
    assert_eq!(
        [o.d_mix, o.grad_t, o.v_c].map(|v| v.val().to_bits()),
        [z.d, z.grad_t, z.conv_vel].map(f64::to_bits),
        "thermohaline"
    );
}

#[test]
fn the_held_factors_are_formed_on_the_trial_and_again_at_each_preparation() {
    let (start, trial) = states();
    let nz = trial.n_zones();
    let j = j_of(&trial, 0.3);
    let held = HeldRotation::form::<Exact>(
        &rot(true, true),
        &trial.ln_r,
        &face_masses(&trial.dm),
        &j,
        G,
    )
    .expect("held");
    assert_eq!(held.fp, info(&trial, &j).fp, "on the trial's radii");
    assert_ne!(held.fp, info(&start, &j).fp, "the start's radii differ");
    let zero = vec![0.0; nz];
    let s = Setup::of(Some(rot(true, true)));
    let off = both(Setup::of(None), &start, &trial, None).f;
    let f = both(s, &start, &trial, Some(&j)).f;
    assert_ne!(f, off, "the rotation moves rows");
    let on = |js: &[f64], jt: &[f64], pre: Option<&[f64]>| {
        run(s, &start, &trial, (Some(js), Some(jt)), pre)
            .expect("rot")
            .f
    };
    // The trial's j_rot, not the start's.
    assert_eq!(on(&zero, &j, None), f, "formed from the trial's j_rot");
    assert_eq!(on(&j, &zero, None), off, "not from the start's");
    // A second preparation after a retry (`on_reject`) forms them again.
    assert_eq!(on(&zero, &zero, Some(&j)), off, "re-formed after j");
    assert_eq!(on(&j, &j, Some(&zero)), f, "re-formed after 0");
}

#[test]
fn the_held_factors_stay_fixed_across_later_passes_of_the_same_try_and_reform_after_reject(
) {
    let (mut start, mut trial) = states();
    let j = j_of(&trial, 0.3);
    start.j_rot = Some(j.clone());
    trial.j_rot = Some(j.clone());
    let mut trial_pass2 = trial.clone();
    // Simulate a contracting rotating star after pass 1 (smaller radii ->
    // higher omega/omega_crit -> different fp_rot / ft_rot if renewed).
    for v in &mut trial_pass2.ln_r {
        *v -= 0.05;
    }
    let cfg = StarConfig::new("basic.net", 0.02, 2.0);
    let micro = Micro::new(&cfg).expect("micro");
    let (d0, _) = micro.evaluate(&start).expect("start micro");
    let (d, _) = micro.evaluate(&trial).expect("trial micro");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.rotation = Some(rot(true, true));
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    let products = StepProducts::default();
    let eval_f = |phys: &StarStructure| -> Vec<f64> {
        let mut lb = LayoutBuilder::default();
        RowContributor::<Exact>::declare(phys, &mut lb).expect("declare");
        let layout: Layout = lb.build(|n| n);
        let nz = trial.n_zones();
        let nb = layout.block_size();
        let mut x = vec![0.0; nz * nb];
        layout.gather(&trial, &mut x).expect("gather");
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
        let mut cw = CostCounters::default();
        RowContributor::<Exact>::prepare_iterate(
            phys,
            &ctx,
            &mut scratch,
            &mut cw,
        )
        .expect("prepare_iterate");
        let mut out = vec![0.0; nz * nb];
        RowContributor::<Exact>::residual(
            phys,
            &ctx,
            &x,
            &mut out,
            &mut scratch,
            &mut cw,
        )
        .expect("residual");
        out
    };

    // Pass 1 forms held fp_rot / gradr_factor from `trial`.
    RowContributor::<Exact>::prepare_structure(
        &mut phys, &start, &trial, &products, trial.dt, &mut w,
    )
    .expect("pass 1");
    let f_pass1 = eval_f(&phys);

    // Pass 2 of the SAME try (no `on_reject`) MUST keep pass 1's factors even
    // though `trial_pass2.ln_r` moved (fails before `#2466` revert).
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        &start,
        &trial_pass2,
        &products,
        trial.dt,
        &mut w,
    )
    .expect("pass 2");
    let f_pass2 = eval_f(&phys);
    assert_eq!(
        f_pass2, f_pass1,
        "pass 2 of the same try must hold pass 1's fp_rot/ft_rot fixed"
    );

    // After `on_reject` (a retry), pass 1 of the retry MUST re-form factors
    // on the new try's state.
    spyres_next_engine::Component::on_reject(&mut phys);
    RowContributor::<Exact>::prepare_structure(
        &mut phys,
        &start,
        &trial_pass2,
        &products,
        trial.dt,
        &mut w,
    )
    .expect("retry pass 1");
    let f_retry = eval_f(&phys);
    assert_ne!(
        f_retry, f_pass1,
        "retry after on_reject must re-form fp_rot/ft_rot on the new try"
    );
}

#[test]
fn settings_and_states_without_a_ported_path_are_refused_by_name() {
    let (start, trial) = states();
    let j = j_of(&trial, 0.3);
    let refused = |rotation, j: Option<&[f64]>| {
        run(Setup::of(rotation), &start, &trial, (j, j), None)
            .err()
            .expect("refused")
    };
    let mut wc = rot(true, true);
    wc.controls.w_div_wc_flag = true;
    run(
        Setup::of(Some(wc)),
        &start,
        &trial,
        (Some(&j), Some(&j)),
        None,
    )
    .expect("w_div_wc_flag is now supported");
    let e = refused(Some(rot(true, true)), None);
    assert!(e.contains("no j_rot"), "{e}");
    let e = refused(None, Some(&j));
    assert!(e.contains("has no rotation"), "{e}");
}

#[test]
fn jacobian_wrt_lnr_matches_central_fd_with_w_div_wc_flag() {
    use spyres_next_engine::state::{StructVar, VarClass};
    use spyres_next_num::linear::BlockTridiagonal;

    let (mut start, mut trial) = states();
    // Pick a high rotation rate in the smooth sigmoid / strong distortion regime.
    let j = j_of(&trial, 0.75);
    start.j_rot = Some(j.clone());
    trial.j_rot = Some(j);

    let mut wc = rot(true, true);
    wc.controls.w_div_wc_flag = true;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d0, _) = micro.evaluate(&start).expect("microphysics");
    let mut phys =
        StarStructure::new(cfg.conv, micro.net.clone(), micro.eos.clone());
    phys.rotation = Some(wc);
    phys.surface = t_tau();
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut phys, &start, &d0, &mut w).expect("prepare");
    let products = StepProducts::default();
    RowContributor::<Exact>::prepare_structure(
        &mut phys, &start, &trial, &products, trial.dt, &mut w,
    )
    .expect("prepare_structure");
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(&phys, &mut lb).expect("declare");
    let layout: Layout = lb.build(|n| n);
    let nz = trial.n_zones();
    let nb = layout.block_size();
    let col_lnr = layout
        .offset(VarClass::Structure(StructVar::LnR))
        .expect("ln_r offset");

    let eval_f_and_j = |t: &State, want_j: bool| {
        let mut x = vec![0.0; nz * nb];
        layout.gather(t, &mut x).expect("gather");
        let (d, _) = micro.evaluate(t).expect("micro");
        let history = vec![x.clone()];
        let stage = StageCoefficients::backward_euler();
        let ctx = AssemblyCtx {
            layout: &layout,
            start: &start,
            trial: t,
            derived: &d,
            stage: &stage,
            history: &history,
            low: &[],
            dt: t.dt,
            extras: &NoExtras,
            products: &products,
            zones: 0..nz,
        };
        let mut scratch = StructureScratch::default();
        let mut w_loc = CostCounters::default();
        RowContributor::<Exact>::prepare_iterate(
            &phys,
            &ctx,
            &mut scratch,
            &mut w_loc,
        )
        .expect("prepare_iterate");
        let mut f = vec![0.0; nz * nb];
        if want_j {
            let mut jac = BlockTridiagonal::zeros(nz, nb);
            RowContributor::<Exact>::residual_and_jacobian(
                &phys,
                &ctx,
                &x,
                &mut f,
                &mut jac,
                &mut scratch,
                &mut w_loc,
            )
            .expect("residual_and_jacobian");
            (f, Some(jac))
        } else {
            RowContributor::<Exact>::residual(
                &phys,
                &ctx,
                &x,
                &mut f,
                &mut scratch,
                &mut w_loc,
            )
            .expect("residual");
            (f, None)
        }
    };

    let (_, jac) = eval_f_and_j(&trial, true);
    let jac = jac.expect("jac");
    let eps = 1.0e-6_f64;
    let mut checked = 0usize;
    for k in [1, nz / 4, nz / 2, (3 * nz) / 4] {
        let mut tp = trial.clone();
        let mut tm = trial.clone();
        tp.ln_r[k] += eps;
        tm.ln_r[k] -= eps;
        let (fp, _) = eval_f_and_j(&tp, false);
        let (fm, _) = eval_f_and_j(&tm, false);
        for row in 0..2 {
            let got = jac.diag[k * nb * nb + col_lnr * nb + row];
            let fd = (fp[k * nb + row] - fm[k * nb + row]) / (2.0 * eps);
            let tol = 1.0e-8_f64.max(1.0e-7 * fd.abs());
            assert!(
                (got - fd).abs() <= tol,
                "k={k} row={row}: jac={got:.12e} fd={fd:.12e} err={:.3e} tol={tol:.3e}",
                (got - fd).abs()
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 8);
}
