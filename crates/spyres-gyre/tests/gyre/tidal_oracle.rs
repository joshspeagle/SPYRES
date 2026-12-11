// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the MESA `26.4.1` GYRE tidal oracle
//! (`benchmarks/fortran_mesa/gyre_tidal_oracles/`): `tidal_coeff_m`
//! (`tidal_cbar`, `tidal_Gbar_1`..`4`, `tidal_Gbar_E`, `tidal_Phi_T`,
//! `tidal_dPhi_T`, `hansen_X`, `hansen_X_RQ`) and the `REAL(16)` intrinsics
//! `cos`, `sin`, `atan2` and `sqrt` (libquadmath `cosq`, `sinq`, `atan2q`,
//! `sqrtq`).

use spyres_gyre::constants::GyreConstants;
use spyres_gyre::model::EvolModel;
use spyres_gyre::orbit_par_m::OrbitPar;
use spyres_gyre::par::ModelPar;
use spyres_gyre::quadmath::{atan2q, cosq, sinq, sqrtq};
use spyres_gyre::tidal_coeff_m::{
    hansen_x, hansen_x_rq, tidal_cbar, tidal_dphi_t, tidal_gbar_1,
    tidal_gbar_2, tidal_gbar_3, tidal_gbar_4, tidal_gbar_e, tidal_phi_t,
};
use spyres_math::Quad;

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_tidal_oracles/mesa_26_4_1_gyre_tidal.hex"
));

fn r(t: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(t, 16).expect("hex"))
}

fn qv(t: &str) -> Quad {
    Quad::from_bits(u128::from_str_radix(t, 16).expect("hex"))
}

/// The driver's `evol_model_t([0.1, 0.5, 1.0], 2e33, 7e10, 4e33, ml_p)`:
/// the tidal routines read only `M_star` and `R_star`.
fn model() -> EvolModel {
    let (global, rows, version) =
        super::wave_smoke::uniform_sphere_mesa_data(5, 0.0, 0.0, 0.0);
    let k = GyreConstants::new();
    let mut ml =
        EvolModel::from_mesa(&ModelPar::default(), &global, &rows, version, &k)
            .expect("from_mesa");
    ml.m_star = 2.0e33;
    ml.r_star = 7.0e10;
    ml
}

#[test]
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn tidal_coefficients_and_quad_intrinsics_match_libgyre_bit_for_bit() {
    // The driver leaves G_GRAVITY at GYRE's default.
    let k = GyreConstants::new();
    let ml = model();
    let mut fails = Vec::new();
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for (n, line) in ORACLE.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let mut check_q = |what: &str, got: Quad, want: Quad| {
            if got.to_bits() != want.to_bits() {
                fails.push(format!(
                    "line {} {what}: got {:032X} want {:032X}",
                    n + 1,
                    got.to_bits(),
                    want.to_bits()
                ));
            }
        };
        match t[0] {
            "Q" => {
                let x = qv(t[1]);
                check_q("cosq", cosq(x), qv(t[2]));
                check_q("sinq", sinq(x), qv(t[3]));
                check_q("sqrtq", sqrtq(x.abs()), qv(t[4]));
            }
            "A" => check_q("atan2q", atan2q(qv(t[1]), qv(t[2])), qv(t[3])),
            "X" => {
                let or_p = OrbitPar {
                    omega_orb: 0.25,
                    q: 0.8,
                    e: r(t[1]),
                    ..OrbitPar::default()
                };
                let (nn, m, kk): (i32, i32, i32) = (
                    t[2].parse().unwrap(),
                    t[3].parse().unwrap(),
                    t[4].parse().unwrap(),
                );
                let got = hansen_x(&or_p, nn, m, kk).expect("hansen_X");
                let got_rq =
                    hansen_x_rq(&or_p, nn, m, kk).expect("hansen_X_RQ");
                for (what, g, w) in
                    [("hansen_X", got, t[5]), ("hansen_X_RQ", got_rq, t[6])]
                {
                    if g.to_bits() != r(w).to_bits() {
                        fails.push(format!(
                            "line {} {what}: got {:016X} want {w}",
                            n + 1,
                            g.to_bits()
                        ));
                    }
                }
            }
            "T" => {
                let mut or_p = OrbitPar {
                    omega_orb: 0.25,
                    q: 0.8,
                    e: r(t[2]),
                    omega_orb_units: t[1].to_string(),
                    ..OrbitPar::default()
                };
                if t[1] == "HZ" {
                    or_p.omega_orb = 1.0e-5;
                }
                let (l, m, kk): (i32, i32, i32) = (
                    t[3].parse().unwrap(),
                    t[4].parse().unwrap(),
                    t[5].parse().unwrap(),
                );
                let got = [
                    tidal_cbar(&ml, &k, &or_p, l, m, kk),
                    tidal_gbar_1(&ml, &k, &or_p, l, m, kk),
                    tidal_gbar_2(&ml, &k, &or_p, l, m, kk),
                    tidal_gbar_3(&ml, &k, &or_p, l, m, kk),
                    tidal_gbar_4(&ml, &k, &or_p, l, m, kk),
                    tidal_gbar_e(&ml, &k, &or_p, l, m, kk),
                    tidal_phi_t(&ml, &k, &or_p, 0.7, l, m, kk),
                    tidal_dphi_t(&ml, &k, &or_p, 0.7, l, m, kk),
                ];
                let names = [
                    "cbar", "Gbar_1", "Gbar_2", "Gbar_3", "Gbar_4", "Gbar_E",
                    "Phi_T", "dPhi_T",
                ];
                for (i, g) in got.into_iter().enumerate() {
                    let g = g.expect(names[i]);
                    if g.to_bits() != r(t[6 + i]).to_bits() {
                        fails.push(format!(
                            "line {} {}: got {:016X} want {}",
                            n + 1,
                            names[i],
                            g.to_bits(),
                            t[6 + i]
                        ));
                    }
                }
            }
            kind => panic!("unknown row kind {kind}"),
        }
        *counts.entry(t[0]).or_default() += 1;
    }
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
    assert_eq!(counts.len(), 4, "row kinds {counts:?}");
}
