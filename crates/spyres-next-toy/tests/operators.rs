// SPDX-License-Identifier: GPL-3.0-or-later
//! Conservation, closed-form and convergence-order checks of the toy
//! operators (burn, mixing, remap), the starting model, and a short
//! evolution through the engine.

use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::MeshPlan;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::Transport;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_num::{CostCounters, Exact, MathPolicy, Plain, Real};
use spyres_next_toy::consts::{FOUR_PI, G, M_SUN};
use spyres_next_toy::eos::eos;
use spyres_next_toy::mesh::remap;
use spyres_next_toy::mixing::ConvectiveMixing;
use spyres_next_toy::mlt::Criterion;
use spyres_next_toy::model::{lane_emden_n3, zams_model};
use spyres_next_toy::network::burn_zone;
use spyres_next_toy::physics::face_masses;
use spyres_next_toy::profile::FaceProfile;
use spyres_next_toy::species::{
    cn_processed, initial_composition, inv_mu, A, H1, HE4, N_SPECIES,
};
use spyres_next_toy::ToyConfig;

fn zams(mass: f64) -> State {
    zams_model::<Exact>(&ToyConfig::baseline(mass))
        .unwrap()
        .state
}

fn species_mass(s: &State, i: usize) -> f64 {
    s.dm.iter()
        .enumerate()
        .map(|(k, m)| m * s.x.get(i, k))
        .sum()
}

#[test]
fn lane_emden_index_three_matches_its_tabulated_first_zero() {
    // xi_1 = 6.89685, -xi_1^2 theta'(xi_1) = 2.01824 (Chandrasekhar 1939,
    // Table 4). RK4 with h = 1e-3 has a global error near 1e-12 here; the
    // linear interpolation to the zero, with theta'' ~ 0.04 at xi_1, errs
    // by about h^2 theta'' / 8 ~ 5e-9 in xi; the tolerance 1e-5 is the
    // rounding of the tabulated values.
    let le = lane_emden_n3();
    let [xi1, theta, mu1] = le[le.len() - 1];
    assert_eq!(theta, 0.0);
    assert!((xi1 - 6.89685).abs() < 1e-5, "xi_1 = {xi1}");
    assert!((mu1 - 2.01824).abs() < 1e-5, "mu_1 = {mu1}");
}

#[test]
fn burn_conserves_mass_number_to_rounding() {
    let molar = |x: [f64; N_SPECIES]| -> [f64; N_SPECIES] {
        std::array::from_fn(|i| x[i] / A[i])
    };
    let hydrogen_rich =
        molar(cn_processed(&initial_composition(0.7, 0.28, 0.02)));
    let helium_rich = molar(initial_composition(0.0, 0.98, 0.02));
    for (rho, t, dt, y0) in [
        (150.0, 1.6e7, 3e16, hydrogen_rich),
        (5.0, 3.2e7, 3e13, hydrogen_rich),
        (1e3, 1.8e8, 1e12, helium_rich),
    ] {
        let b = burn_zone::<Exact>(Exact::ln(rho), Exact::ln(t), &y0, dt, 0)
            .unwrap_or_else(|e| panic!("rho {rho} T {t} dt {dt}: {e}"));
        let before: f64 = y0.iter().zip(A).map(|(y, a)| y * a).sum();
        let after: f64 = b.y.iter().zip(A).map(|(y, a)| y * a).sum();
        assert!(
            (after - before).abs() < 1e-14,
            "rho {rho} T {t}: {before} -> {after}"
        );
        assert!(b.y.iter().all(|v| *v >= 0.0));
    }
}

#[test]
fn backward_euler_burn_converges_at_first_order() {
    // Hydrogen burning at fixed solar-centre conditions over a time in
    // which X drops from 0.70 to about 0.35. Backward Euler's global error
    // is c dt + O(dt^2), so successive error ratios approach 2; at 32 to
    // 256 steps the O(dt^2) part is a few percent of the error, and the
    // observed orders must lie within 0.1 of one.
    let y0: [f64; N_SPECIES] = {
        let x = cn_processed(&initial_composition(0.7, 0.28, 0.02));
        std::array::from_fn(|i| x[i] / A[i])
    };
    let (lr, lt, total) = (Exact::ln(150.0), Exact::ln(1.6e7), 1.5e17);
    let run = |n: u32| {
        let mut y = y0;
        let dt = total / f64::from(n);
        for _ in 0..n {
            y = burn_zone::<Exact>(lr, lt, &y, dt, 0).unwrap().y;
        }
        y[H1] * A[H1]
    };
    let reference = run(65_536);
    let errs: Vec<f64> = [32, 64, 128, 256]
        .iter()
        .map(|n| (run(*n) - reference).abs())
        .collect();
    for w in errs.windows(2) {
        let order = Exact::log10(w[0] / w[1]) / Exact::log10(2.0);
        assert!(
            (order - 1.0).abs() < 0.1,
            "observed order {order} (errors {errs:?})"
        );
    }
}

#[test]
fn zams_model_is_in_thermal_equilibrium_and_satisfies_the_virial_theorem() {
    for mass in [1.3, 16.0] {
        let s = zams(mass);
        let cfg = ToyConfig::baseline(mass);
        let prof = FaceProfile::<Exact>::of(&s, cfg.conv).unwrap();
        // Relaxation stops at |L / L_nuc - 1| < 1e-5.
        assert!((s.lum[0] / prof.l_nuc(&s.dm) - 1.0).abs() < 1e-5);
        assert!((face_masses(&s.dm)[0] / (mass * M_SUN) - 1.0).abs() < 1e-14);
        // Virial theorem for hydrostatic equilibrium with a vanishing
        // surface pressure: sum 3 P / rho dm = sum G m / r dm. The
        // midpoint quadrature errs at second order in the cell size, and
        // the photospheric pressure term is ~1e-10 of the total, so the
        // two sides agree to 1e-3 at the baseline mesh (stated tolerance).
        let m = face_masses(&s.dm);
        let nz = s.n_zones();
        let (mut lhs, mut rhs) = (0.0, 0.0);
        for k in 0..nz {
            let p = Exact::exp(prof.ln_p[k]);
            lhs += 3.0 * p / Exact::exp(s.ln_rho[k]) * s.dm[k];
            let m_in = if k + 1 < nz { m[k + 1] } else { 0.0 };
            let r_out = Exact::exp(s.ln_r[k]);
            let r_in = if k + 1 < nz {
                Exact::exp(s.ln_r[k + 1])
            } else {
                0.0
            };
            rhs += G * (m[k] + m_in) / (r_out + r_in) * s.dm[k];
        }
        assert!(
            (lhs / rhs - 1.0).abs() < 1e-3,
            "{mass} Msun: virial ratio {}",
            lhs / rhs
        );
    }
}

#[test]
fn convective_mixing_conserves_species_and_homogenises_the_core() {
    let mut s = zams(1.3);
    // The Schwarzschild criterion, so the imposed composition gradient
    // does not itself stabilise the core (it would under Ledoux).
    let mut cfg = ToyConfig::baseline(1.3);
    cfg.conv.criterion = Criterion::Schwarzschild;
    let nz = s.n_zones();
    // A hydrogen gradient through the inner 300 cells (kept in the sum).
    for k in nz - 300..nz {
        #[allow(clippy::cast_precision_loss)] // small cell offsets
        let d = 0.1 * ((k + 300 - nz) as f64) / 300.0;
        s.x.set(H1, k, s.x.get(H1, k) - d);
        s.x.set(HE4, k, s.x.get(HE4, k) + d);
    }
    let before: Vec<f64> =
        (0..N_SPECIES).map(|i| species_mass(&s, i)).collect();
    let prof = FaceProfile::<Exact>::of(&s, cfg.conv).unwrap();
    let mut mix = ConvectiveMixing::new(cfg.conv);
    let mut w = CostCounters::default();
    // A step far longer than the convective turnover time.
    Transport::<Exact>::split_step(
        &mut mix,
        &mut s,
        &Derived::default(),
        &spyres_next_engine::products::StepProducts::default(),
        1e15,
        &mut w,
    )
    .unwrap();
    for (i, b) in before.iter().enumerate() {
        let a = species_mass(&s, i);
        assert!(
            (a - b).abs() <= 1e-13 * before[H1],
            "species {i}: {b:e} -> {a:e}"
        );
    }
    // Cells whose faces are all convective, from the centre out, end at a
    // common composition.
    let mut k = nz - 1;
    while k > 0 && prof.y_conv[k] > 0.0 {
        k -= 1;
    }
    let core: Vec<f64> = (k + 1..nz).map(|j| s.x.get(H1, j)).collect();
    assert!(core.len() >= 5, "convective core has {} cells", core.len());
    let spread = core.iter().fold(0.0_f64, |a, v| a.max((v - core[0]).abs()));
    assert!(spread < 1e-10, "core X spread {spread:e}");
}

#[test]
fn remap_conserves_mass_species_volume_and_internal_energy() {
    let s = zams(1.3);
    let cfg = ToyConfig::baseline(1.3);
    // Split every third cell, merge the next two pairs, copy the rest.
    let mut dm = Vec::new();
    let mut k = 0;
    while k < s.n_zones() {
        match k % 7 {
            0 => {
                let h = 0.5 * s.dm[k];
                dm.extend([h, s.dm[k] - h]);
                k += 1;
            }
            3 if k + 1 < s.n_zones() => {
                dm.push(s.dm[k] + s.dm[k + 1]);
                k += 2;
            }
            _ => {
                dm.push(s.dm[k]);
                k += 1;
            }
        }
    }
    let plan = MeshPlan { dm };
    let mut out = s.clone();
    let term = remap::<Exact>(&plan, &s, &mut out, cfg.conv).unwrap();
    // The estimate is the relative total-energy change, set by the
    // gravitational energy of the moved mass, second order in cell size.
    assert_eq!(term.source, ErrorSource::Remap);
    assert!(
        term.value > 0.0 && term.value < 1e-3,
        "remap {:e}",
        term.value
    );
    let totals = |st: &State| {
        let mut vol = 0.0;
        let mut eint = 0.0;
        for k in 0..st.n_zones() {
            let mut x = [0.0; N_SPECIES];
            for (i, xi) in x.iter_mut().enumerate() {
                *xi = st.x.get(i, k);
            }
            let e = eos(
                Plain::<Exact>::new(st.ln_rho[k]),
                Plain::new(st.ln_t[k]),
                inv_mu(&x),
            )
            .e
            .val();
            vol += st.dm[k] * Exact::exp(-st.ln_rho[k]);
            eint += st.dm[k] * e;
        }
        (st.dm.iter().sum::<f64>(), vol, eint)
    };
    let (m0, v0, e0) = totals(&s);
    let (m1, v1, e1) = totals(&out);
    // Mass is summed in a different order; volume and energy go through
    // exp/ln and the EOS inversion (converged to 1e-14 in ln T).
    assert!((m1 / m0 - 1.0).abs() < 1e-14);
    assert!((v1 / v0 - 1.0).abs() < 1e-12, "volume {v0:e} -> {v1:e}");
    assert!((e1 / e0 - 1.0).abs() < 1e-12, "energy {e0:e} -> {e1:e}");
    for i in 0..N_SPECIES {
        let (a, b) = (species_mass(&s, i), species_mass(&out, i));
        assert!((a - b).abs() <= 1e-14 * m0, "species {i}");
    }
    // The outer radius follows from the conserved volume.
    let r3 = 3.0 * v0 / FOUR_PI;
    assert!((Exact::exp(3.0 * out.ln_r[0]) / r3 - 1.0).abs() < 1e-12);
}

#[test]
fn engine_evolution_conserves_mass_and_composition_sums() {
    let cfg = ToyConfig::baseline(1.3);
    let start = zams(1.3);
    let m0: f64 = start.dm.iter().sum();
    let mut engine = Engine::new(
        cfg.components::<Exact>(false),
        NoExtras,
        start,
        cfg.engine_settings().unwrap(),
    )
    .unwrap();
    let mut last_age = 0.0;
    for _ in 0..40 {
        assert!(matches!(
            engine.step().unwrap(),
            StepOutcome::Accepted { .. }
        ));
        let s = engine.state();
        assert!(s.age > last_age);
        last_age = s.age;
        let m: f64 = s.dm.iter().sum();
        assert!((m / m0 - 1.0).abs() < 1e-13);
        for k in 0..s.n_zones() {
            let sum: f64 = (0..N_SPECIES).map(|i| s.x.get(i, k)).sum();
            assert!((sum - 1.0).abs() < 1e-12, "zone {k}: sum X = {sum}");
        }
    }
    assert_eq!(engine.work().steps, 40);
}
