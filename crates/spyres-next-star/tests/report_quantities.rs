// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's report quantities read by stop conditions and case hooks
//! (`#2225`, [`spyres_next_star::report`]): core masses, central means
//! and mixing regions against the frozen engine's ports of the same MESA
//! routines (oracle only), and burning powers, `find0` and `conv_mx1` on
//! hand cases with exact answers.

#![allow(clippy::float_cmp)]

use spyres_chem::NuclideCatalog;
use spyres_const::MixingType;
use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_star::consts::{L_SUN, M_SUN};
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::physics::face_masses;
use spyres_next_star::report::{
    conv_mx1, find0, mixing_regions, Report, ReportControls,
};
use spyres_next_star::species::Species;
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::{StarControls, StarJobControls, StarModel};

const NAMES: [&str; 7] = ["h1", "he4", "c12", "o16", "ne20", "si28", "fe56"];
const A: [f64; 7] = [1.0, 4.0, 12.0, 16.0, 20.0, 28.0, 56.0];
const Z: [f64; 7] = [1.0, 2.0, 6.0, 8.0, 10.0, 14.0, 26.0];

fn species() -> Species {
    Species::new(
        NAMES.iter().map(|s| (*s).to_owned()).collect(),
        A.to_vec(),
        Z.to_vec(),
    )
    .expect("species")
}

/// A smooth step from 0 (outside) to 1 (inside) at mass fraction `q0` of
/// width `w`, as a function of the cell-centre mass fraction `q`.
fn step(q: f64, q0: f64, w: f64) -> f64 {
    1.0 / (1.0 + ((q - q0) / w).exp())
}

/// A star of `nz` cells (surface first) of total mass `mass` (Msun) above an
/// inner mass `m_center` (Msun), with cell masses growing inward by
/// `ratio`, and layers: H envelope, He shell inside `q_he`, CO inside
/// `q_co`, iron inside `q_fe` (no iron when `q_fe <= 0`).
fn star(
    nz: usize,
    mass: f64,
    m_center: f64,
    ratio: f64,
    (q_he, q_co, q_fe): (f64, f64, f64),
) -> State {
    let mut dm: Vec<f64> = (0..nz).map(|k| ratio.powi(k as i32)).collect();
    let tot: f64 = dm.iter().sum();
    for v in &mut dm {
        *v *= mass * M_SUN / tot;
    }
    let m = face_masses(&dm);
    let mut x = SpeciesMajor::zeros(NAMES.len(), nz);
    for k in 0..nz {
        let qc = (m[k] - 0.5 * dm[k]) / m[0];
        let fe = if q_fe > 0.0 {
            step(qc, q_fe, 0.004)
        } else {
            0.0
        };
        let co = step(qc, q_co, 0.01) * (1.0 - fe);
        let he = step(qc, q_he, 0.02) * (1.0 - fe - co);
        let h = 1.0 - fe - co - he;
        // CO split 40/55 with a little Ne and Si; iron with a trace of Si.
        let vals = [
            h,
            he,
            0.4 * co,
            0.55 * co,
            0.03 * co,
            0.02 * co + 0.01 * fe,
            0.99 * fe,
        ];
        for (j, v) in vals.iter().enumerate() {
            x.set(j, k, *v);
        }
    }
    State {
        ln_rho: (0..nz).map(|k| -2.0 + 0.01 * k as f64).collect(),
        ln_t: (0..nz).map(|k| 13.0 + 0.003 * k as f64).collect(),
        ln_r: vec![25.0; nz],
        lum: vec![3.828e33; nz],
        x,
        inner: spyres_next_engine::state::InnerBoundary {
            m: m_center * M_SUN,
            r: 0.0,
            l: 0.0,
        },
        dm,
        ..State::default()
    }
}

/// The frozen engine's model of the same cells, with MESA's `q` and `dq`
/// formed as [`Report`] forms them, so the comparison is of the core
/// search and interpolation alone.
fn frozen(s: &State, ctl: &ReportControls) -> StarModel {
    let nz = s.n_zones();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut ctrl = StarControls::default();
    let ts = &mut ctrl.ts_stop;
    ts.he_core_boundary_h1_fraction = ctl.he_core_boundary_h1_fraction;
    ts.co_core_boundary_he4_fraction = ctl.co_core_boundary_he4_fraction;
    ts.fe_core_boundary_si28_fraction = ctl.fe_core_boundary_si28_fraction;
    ts.min_boundary_fraction = ctl.min_boundary_fraction;
    ctrl.output.center_avg_value_dq = ctl.center_avg_value_dq;
    let mut m = StarModel::new(nz, chem_id, StarJobControls::default(), ctrl);
    let fm = face_masses(&s.dm);
    m.xmstar = fm[0];
    m.m_center = s.inner.m;
    m.mstar = m.m_center + m.xmstar;
    for k in 0..nz {
        m.q[k] = fm[k] / fm[0];
        m.dq[k] = s.dm[k] / fm[0];
        m.ye[k] = 0.5;
        for j in 0..NAMES.len() {
            m.cell_xa_mut(k)[j] = s.x.get(j, k);
        }
    }
    m
}

/// He and CO core masses equal the frozen engine's `get_core_info` port
/// bit for bit, on layered stars across resolutions, cell-mass gradings,
/// an inert inner core, negative (dominant-species) boundary controls,
/// and an iron core that ends the search.
#[test]
fn core_masses_match_the_frozen_get_core_info_bit_for_bit() {
    let sp = species();
    let layers = [
        (0.3, 0.12, 0.0),
        (0.5, 0.25, 0.0),
        (0.45, 0.2, 0.08),
        (0.45, 0.05, 0.08),
        (0.9, 0.0, 0.0),
    ];
    let ctls = [
        ReportControls::default(),
        ReportControls {
            he_core_boundary_h1_fraction: -1.0,
            co_core_boundary_he4_fraction: -1.0,
            ..ReportControls::default()
        },
        ReportControls {
            fe_core_boundary_si28_fraction: -1.0,
            min_boundary_fraction: 0.3,
            ..ReportControls::default()
        },
    ];
    let mut checked = 0;
    for &nz in &[40, 200, 801] {
        for &ratio in &[1.0, 1.004] {
            for &mc in &[0.0, 0.3] {
                for &lay in &layers {
                    for ctl in &ctls {
                        let s = star(nz, 6.0, mc, ratio, lay);
                        let r = Report::new(&s, &sp, &[], *ctl);
                        let f = compute_core_masses(&frozen(&s, ctl));
                        let (he, co) = (
                            r.he_core_mass().expect("he core"),
                            r.co_core_mass().expect("co core"),
                        );
                        assert_eq!(
                            he.to_bits(),
                            f.he_core_mass.to_bits(),
                            "he: nz {nz} ratio {ratio} mc {mc} {lay:?} \
                             {ctl:?}: {he:e} vs {:e}",
                            f.he_core_mass
                        );
                        assert_eq!(
                            co.to_bits(),
                            f.co_core_mass.to_bits(),
                            "co: nz {nz} ratio {ratio} mc {mc} {lay:?} \
                             {ctl:?}: {co:e} vs {:e}",
                            f.co_core_mass
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 3 * 2 * 2 * 5 * 3);
}

/// The layered stars do have the cores the comparison is about: a He core
/// and a CO core inside it, and none with the iron core's early exit.
#[test]
fn the_layered_stars_have_nonzero_cores_except_past_an_iron_core() {
    let sp = species();
    let ctl = ReportControls::default();
    let s = star(200, 6.0, 0.0, 1.0, (0.5, 0.25, 0.0));
    let r = Report::new(&s, &sp, &[], ctl);
    let (he, co) = (r.he_core_mass().unwrap(), r.co_core_mass().unwrap());
    // The boundary is found in the first cell inward with h1 <= 0.1, at
    // q = 0.5 - 0.02 ln 9 of the step profile, to within a cell (6/200
    // Msun); the CO boundary at he4 <= 0.1 lies inside q = 0.25.
    let q_he = 0.5 - 0.02 * 9.0_f64.ln();
    assert!((he - 6.0 * q_he).abs() < 0.03, "{he}");
    assert!(co > 0.0 && co < 6.0 * 0.25, "{co}");
    // With iron inside, the iron test at the first iron-rich cell ends the
    // search, but He and CO are found further out first.
    let s = star(200, 6.0, 0.0, 1.0, (0.45, 0.2, 0.08));
    let r = Report::new(&s, &sp, &[], ctl);
    assert!(r.he_core_mass().unwrap() > 0.0);
    assert!(r.co_core_mass().unwrap() > 0.0);
    // With the CO boundary inside the iron, the search ends first: no CO
    // core (`exit`, `report.f90:1118`).
    let s = star(200, 6.0, 0.0, 1.0, (0.45, 0.05, 0.08));
    let r = Report::new(&s, &sp, &[], ctl);
    assert!(r.he_core_mass().unwrap() > 0.0);
    assert_eq!(r.co_core_mass().unwrap(), 0.0);
}

/// When the cells on both sides of the crossing have the same dominant
/// species, both differences are zero and the boundary sits midway between
/// the two centres (`report.f90:1242-1243`), as in the frozen port.
#[test]
fn the_same_dominant_species_on_both_sides_puts_the_boundary_midway() {
    let sp = species();
    let mut s = star(10, 1.0, 0.0, 1.0, (0.9, 0.0, 0.0));
    for k in 0..10 {
        for j in 0..NAMES.len() {
            s.x.set(j, k, 0.0);
        }
        let h = if k == 0 { 0.4 } else { 0.05 };
        s.x.set(0, k, h);
        s.x.set(1, k, 1.0 - h);
    }
    let r = Report::new(&s, &sp, &[], ReportControls::default());
    let f = compute_core_masses(&frozen(&s, &ReportControls::default()));
    assert_eq!(
        r.he_core_mass().unwrap().to_bits(),
        f.he_core_mass.to_bits()
    );
}

/// A boundary inside the innermost cell gives MESA's zero mass (it
/// returns before setting it), and one in the outermost cell the star's
/// mass, as the frozen port does.
#[test]
fn boundaries_in_the_end_cells_follow_get_info_at_q() {
    let sp = species();
    let ctl = ReportControls::default();
    // Whole star He: the boundary is the outer face, `core_q = 1`.
    let mut s = star(30, 2.0, 0.1, 1.0, (0.9, 0.0, 0.0));
    for k in 0..30 {
        s.x.set(0, k, 0.0);
        s.x.set(1, k, 1.0);
    }
    let r = Report::new(&s, &sp, &[], ctl);
    let want = (0.1 * M_SUN + face_masses(&s.dm)[0]) / M_SUN;
    assert_eq!(r.he_core_mass().unwrap(), want);
    let f = compute_core_masses(&frozen(&s, &ctl));
    assert_eq!(
        r.he_core_mass().unwrap().to_bits(),
        f.he_core_mass.to_bits()
    );
    // Only the innermost cell He-rich: the crossing lies between the two
    // innermost centres, in the innermost cell, and the mass is zero.
    let mut s = star(30, 2.0, 0.0, 1.0, (0.9, 0.0, 0.0));
    for k in 0..30 {
        let h = if k == 29 { 0.01 } else { 0.7 };
        s.x.set(0, k, h);
        s.x.set(1, k, 1.0 - h);
        for j in 2..NAMES.len() {
            s.x.set(j, k, 0.0);
        }
    }
    let r = Report::new(&s, &sp, &[], ctl);
    let f = compute_core_masses(&frozen(&s, &ctl));
    assert_eq!(
        r.he_core_mass().unwrap().to_bits(),
        f.he_core_mass.to_bits()
    );
}

/// `center_value` and `center_avg_x` equal the frozen ports bit for bit,
/// for central averaging masses inside the innermost cell and across many.
#[test]
fn central_means_match_the_frozen_center_value_bit_for_bit() {
    let sp = species();
    for &cdq in &[1e-8, 1e-3, 0.2, 2.0] {
        let ctl = ReportControls {
            center_avg_value_dq: cdq,
            ..ReportControls::default()
        };
        let s = star(300, 3.0, 0.0, 1.003, (0.5, 0.25, 0.0));
        let r = Report::new(&s, &sp, &[], ctl);
        let m = frozen(&s, &ctl);
        let want =
            spyres_star::io::report::scalars::center_value(&m, &s.ln_rho)
                .expect("frozen center_value");
        assert_eq!(r.center_value(&s.ln_rho).to_bits(), want.to_bits());
        for j in 0..NAMES.len() {
            let want = spyres_star::io::report::scalars::center_avg_x_slot(
                &m,
                Some(j),
            )
            .expect("frozen center_avg_x");
            assert_eq!(
                r.center_avg_x(Some(j)).to_bits(),
                want.to_bits(),
                "species {j} cdq {cdq}"
            );
        }
        assert_eq!(r.center_avg_x(None), 0.0);
    }
}

/// Burning powers are MESA's category sums: exact on cells and powers
/// that are powers of two; zero under `eps_nuc_factor = 0`; an error
/// without the network's categories.
#[test]
fn burning_powers_are_the_category_sums() {
    let sp = species();
    let nz = 8;
    let mut s = star(nz, 1.0, 0.0, 1.0, (0.5, 0.0, 0.0));
    s.dm = (0..nz).map(|k| f64::from(1u32 << k) * 1e30).collect();
    let mut cats = vec![0.0; NUM_EPS_CATEGORIES * nz];
    for k in 0..nz {
        cats[k * NUM_EPS_CATEGORIES] = 2.0; // pp
        cats[k * NUM_EPS_CATEGORIES + 1] = 4.0; // cno
        cats[k * NUM_EPS_CATEGORIES + 2] = 0.5; // 3alf
        cats[k * NUM_EPS_CATEGORIES + 3] = 1e9; // not read
    }
    let tot = 255.0 * 1e30;
    let r = Report::new(&s, &sp, &cats, ReportControls::default());
    assert_eq!(
        r.power_h_burn().unwrap(),
        tot * 2.0 / L_SUN + tot * 4.0 / L_SUN
    );
    assert_eq!(r.power_he_burn().unwrap(), tot * 0.5 / L_SUN);
    assert_eq!(r.l_surf(), s.lum[0] / L_SUN);
    let off = ReportControls {
        eps_nuc_factor: 0.0,
        ..ReportControls::default()
    };
    let r = Report::new(&s, &sp, &cats, off);
    assert_eq!(r.power_h_burn().unwrap(), 0.0);
    assert_eq!(r.power_he_burn().unwrap(), 0.0);
    let r = Report::new(&s, &sp, &[], ReportControls::default());
    assert!(r.power_h_burn().is_err());
}

/// `find0` is the zero of the line, clipped into a bracketing interval.
#[test]
fn find0_is_the_zero_of_the_line_kept_inside_the_bracket() {
    assert_eq!(find0(0.0, -1.0, 4.0, 3.0), 1.0);
    assert_eq!(find0(2.0, 1.0, 2.0, 1.0), 2.0);
    // Not bracketing: the extrapolated zero is kept.
    assert_eq!(find0(1.0, 1.0, 2.0, 2.0), 0.0);
}

fn frozen_type(c: MixClass) -> MixingType {
    match c {
        MixClass::None => MixingType::NoMixing,
        MixClass::Convective => MixingType::ConvectiveMixing,
        MixClass::Overshoot => MixingType::OvershootMixing,
        MixClass::Semiconvective => MixingType::SemiconvectiveMixing,
        MixClass::Thermohaline => MixingType::ThermohalineMixing,
        MixClass::Rotation => MixingType::RotationMixing,
        MixClass::Minimum => MixingType::MinimumMixing,
        MixClass::Crystallized => MixingType::Crystallized,
        MixClass::PhaseSeparation => MixingType::PhaseSeparationMixing,
    }
}

/// Mixing regions equal the frozen `get_mixing_regions` port, including
/// runs that touch the centre and more than `max_num_mixing_regions`.
#[test]
fn mixing_regions_match_the_frozen_port() {
    use MixClass::{Convective as C, None as N, Overshoot as O};
    let mut cases: Vec<Vec<MixClass>> = vec![
        vec![N, C, C, N, O, C, C, C],
        vec![C, C, N, N, C],
        vec![N, N, N],
        vec![C; 5],
    ];
    cases.push((0..450).map(|k| if k % 2 == 0 { C } else { N }).collect());
    let cat = NuclideCatalog::builtin_ref();
    for classes in cases {
        let nz = classes.len();
        let mut m = StarModel::new(
            nz,
            vec![cat.get_nuclide_index("h1").unwrap()],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.mixing_type = classes.iter().map(|c| frozen_type(*c)).collect();
        let want: Vec<(MixingType, usize, usize)> =
            spyres_star::io::report::summaries::get_mixing_regions(&m);
        let got: Vec<(MixingType, usize, usize)> = mixing_regions(&classes)
            .into_iter()
            .map(|(c, t, b)| (frozen_type(c), t, b))
            .collect();
        assert_eq!(got, want, "{classes:?}");
    }
}

/// `conv_mx1` is the largest convective region by `dq`, each end at
/// `q - cz_bdy_dq`; zero without convection.
#[test]
fn conv_mx1_takes_the_largest_convective_region() {
    use MixClass::{Convective as C, None as N, Overshoot as O};
    let nz = 10;
    let q: Vec<f64> = (0..nz).map(|k| (nz - k) as f64 / nz as f64).collect();
    let mut t = MixTable {
        class: vec![N, C, C, N, O, O, O, C, C, C],
        q,
        dq: vec![0.1; nz],
        cz_bdy_dq: vec![0.0; nz],
        ..MixTable::default()
    };
    t.cz_bdy_dq[7] = 0.025;
    // Regions: C faces 1-2 (dq 0.2), O 4-6 (not convective), C 7-9 (0.3).
    assert_eq!(conv_mx1(&t), (t.q[7] - 0.025, t.q[9]));
    t.class = vec![N; nz];
    assert_eq!(conv_mx1(&t), (0.0, 0.0));
}

/// `center_gamma` is `center_value(gam)` with MESA's plasma coupling of
/// each cell (`micro.f90:480-481`), bit for bit against the frozen
/// engine's ingredients: its composition moments
/// (`get_composition_info`), its `gam` formula and constants
/// (`spyres-star` `micro.rs`) and its `center_value`, over several
/// central averaging masses.
#[test]
fn center_gamma_matches_the_frozen_plasma_coupling_bit_for_bit() {
    use spyres_const::{AVO, FOUR_THIRDS_PI, KERG, ONE_THIRD, QE};
    let sp = species();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    for &cdq in &[1e-8, 1e-3, 0.2] {
        let ctl = ReportControls {
            center_avg_value_dq: cdq,
            ..ReportControls::default()
        };
        let s = star(300, 1.2, 0.0, 1.003, (0.5, 0.25, 0.0));
        let r = Report::new(&s, &sp, &[], ctl);
        let m = frozen(&s, &ctl);
        let gam: Vec<f64> = (0..s.n_zones())
            .map(|k| {
                let x: Vec<f64> =
                    (0..NAMES.len()).map(|j| s.x.get(j, k)).collect();
                let c =
                    spyres_chem::get_composition_info(cat, &chem_id, &x, true)
                        .expect("composition");
                let rho = spyres_math::exp(s.ln_rho[k]);
                let t = spyres_math::exp(s.ln_t[k]);
                c.z53bar
                    * QE
                    * QE
                    * spyres_math::pow(
                        FOUR_THIRDS_PI * AVO * rho * c.zbar / c.abar,
                        ONE_THIRD,
                    )
                    / (KERG * t)
            })
            .collect();
        let want = spyres_star::io::report::scalars::center_value(&m, &gam)
            .expect("frozen center_value");
        assert!(want > 0.0 && want.is_finite());
        assert_eq!(r.center_gamma().to_bits(), want.to_bits(), "cdq {cdq}");
    }
}
