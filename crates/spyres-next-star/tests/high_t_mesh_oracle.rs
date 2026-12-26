//! Oracle for MESA's mesh coefficient at high central temperature
//! (`star/private/adjust_mesh.f90:143-152`): the remesher's
//! [`MeshControls::gval_delta_coeff`] against the frozen engine's
//! `eval_effective_mesh_delta_coeff`, bit for bit, below, at, inside and
//! above the blend, for MESA's defaults and for other controls (`#2225`).

use spyres_chem::NuclideCatalog;
use spyres_next_star::remesh::{HighTCoeff, MeshControls};
use spyres_star::mesh::adjust::eval_effective_mesh_delta_coeff;
use spyres_star::{StarControls, StarJobControls, StarModel};

const LN10: f64 = std::f64::consts::LN_10;

/// The frozen engine's coefficient of a one-cell model at central `ln_t`
/// (basic.net's species, so its heaviest-isotope factors are MESA's
/// defaults of 1 and are skipped, `adjust_mesh.f90:171-179`).
fn frozen(base: f64, h: HighTCoeff, ln_t: f64) -> f64 {
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut controls = StarControls::default();
    controls.mesh_delta_coeff = base;
    let mut m =
        StarModel::new(1, chem_id, StarJobControls::default(), controls);
    m.ln_t[0] = ln_t;
    let mut mw = m.controls.mix_wind.clone();
    mw.mesh_delta_coeff_for_hight = h.coeff;
    mw.logt_max_for_standard_mesh_delta_coeff = h.log_t_max_standard;
    mw.logt_min_for_hight_mesh_delta_coeff = h.log_t_min_high;
    eval_effective_mesh_delta_coeff(&m, &mw)
}

/// Central log T points: well below, at the lower edge, inside (a dense
/// sweep and points next to both edges), at the upper edge, and above.
fn points(h: HighTCoeff) -> Vec<f64> {
    let (lo, hi) = (h.log_t_max_standard, h.log_t_min_high);
    let mut p = vec![lo - 1.0, lo, lo + 1e-9, hi - 1e-9, hi, hi + 0.2, 10.0];
    let n = 2000;
    p.extend(
        (0..=n).map(|i| {
            (lo - 0.1) + (hi - lo + 0.2) * f64::from(i) / f64::from(n)
        }),
    );
    p
}

#[test]
fn the_high_temperature_coefficient_matches_the_frozen_engine_bit_for_bit_around_the_blend(
) {
    let cases = [
        // MESA's defaults (controls.defaults).
        (
            1.0,
            HighTCoeff {
                coeff: 3.0,
                log_t_max_standard: 9.0,
                log_t_min_high: 9.5,
            },
        ),
        (
            0.7,
            HighTCoeff {
                coeff: 2.25,
                log_t_max_standard: 8.5,
                log_t_min_high: 9.2,
            },
        ),
        // Equal coefficients: MESA still blends.
        (
            1.3,
            HighTCoeff {
                coeff: 1.3,
                log_t_max_standard: 9.0,
                log_t_min_high: 9.5,
            },
        ),
    ];
    let (mut inside, mut below, mut above) = (0, 0, 0);
    for (base, h) in cases {
        let c = MeshControls {
            delta_coeff: base,
            high_t: Some(h),
            ..MeshControls::default()
        };
        for lgt in points(h) {
            for ln_t in
                [lgt * LN10, (lgt * LN10).next_up(), (lgt * LN10).next_down()]
            {
                let ours = c.gval_delta_coeff(ln_t);
                let theirs = frozen(base, h, ln_t);
                assert_eq!(
                    ours.to_bits(),
                    theirs.to_bits(),
                    "base {base} {h:?} ln T {ln_t:e}: ours {ours:e} frozen {theirs:e}"
                );
                let l = ln_t / LN10;
                if l <= h.log_t_max_standard {
                    below += 1;
                } else if l >= h.log_t_min_high {
                    above += 1;
                } else {
                    inside += 1;
                }
            }
        }
    }
    // Every region is reached (the sweep alone gives each case hundreds of
    // points below and above and over a thousand inside).
    assert!(
        below >= 3 * 100 && above >= 3 * 100 && inside >= 3 * 1000,
        "{below} {inside} {above}"
    );
}

#[test]
fn without_the_high_temperature_setting_the_coefficient_is_mesh_delta_coeff_at_every_temperature(
) {
    let c = MeshControls {
        delta_coeff: 0.7,
        ..MeshControls::default()
    };
    assert!(c.high_t.is_none());
    for lgt in [6.0, 9.0, 9.3, 9.5, 10.0] {
        assert_eq!(c.gval_delta_coeff(lgt * LN10).to_bits(), 0.7_f64.to_bits());
    }
}
