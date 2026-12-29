// SPDX-License-Identifier: GPL-3.0-or-later
//! `ns_he`, `ns_c` and `ns_h`: gravity with the factors of the
//! Tolman-Oppenheimer-Volkoff equation.
//!
//! The three cases point MESA's `other_cgrav` at `my_other_cgrav`
//! (`src/run_star_extras.f90:52`, `src/other_cgrav.inc:5-48`, the same
//! files in all three): at face `k`, with `G = standard_cgrav`, `m = m(k)`
//! and `r = r(k)`,
//!
//! `cgrav(k) = G f1 f2 / f3`, `f1 = 1 + P / (rho c^2)`,
//! `f2 = 1 + 4 pi r^3 P / (m c^2)`, `f3 = 1 - 2 G m / (r c^2)`,
//!
//! with `rho` and `P = Peos` the plain means of cells `k - 1` and `k`, and
//! `f1 = f2 = 1` at the surface face (`:20-31`). The routine stops the run
//! on a bad value (`:32-45`); the engine's check of the result
//! ([`spyres_next_star::cgrav::check`]) fails the try instead. Nothing else
//! in the extras changes the run.

use std::sync::Arc;

use spyres_next_star::cgrav::{CgravRule, CgravView};
use spyres_next_star::consts::{C_LIGHT, FOUR_PI, G};
use spyres_next_star::hooks::{Declaration, OtherDecl, OtherUse, StarHooks};

/// `my_other_cgrav` of the three neutron-star envelope cases.
#[derive(Debug, Clone, Copy)]
pub struct TovGravity {
    decl: &'static Declaration,
}

impl TovGravity {
    /// The hooks of case `case`; `None` for any other case.
    #[must_use]
    pub fn for_case(case: &str) -> Option<Self> {
        matches!(case, "ns_he" | "ns_c" | "ns_h").then_some(Self { decl: &NS })
    }

    /// `cgrav(k)` at every face of `v` (`src/other_cgrav.inc:17-31`), in
    /// upstream's order of operations.
    #[must_use]
    pub fn cgrav(v: &CgravView<'_>) -> Vec<f64> {
        let c2 = C_LIGHT * C_LIGHT;
        (0..v.r.len())
            .map(|k| {
                let (r, m) = (v.r[k], v.m[k]);
                // MESA's `0.5d0*(x(k-1) + x(k))` (`other_cgrav.inc:22-23`),
                // in its order.
                #[allow(clippy::manual_midpoint)]
                let (f1, f2) = if k > 0 {
                    let rho = 0.5 * (v.rho[k - 1] + v.rho[k]);
                    let p = 0.5 * (v.peos[k - 1] + v.peos[k]);
                    (
                        1.0 + p / (rho * c2),
                        1.0 + FOUR_PI * (r * r * r) * p / (m * c2),
                    )
                } else {
                    (1.0, 1.0)
                };
                let f3 = 1.0 - 2.0 * G * m / (r * c2);
                G * f1 * f2 / f3
            })
            .collect()
    }
}

impl StarHooks for TovGravity {
    fn declaration(&self) -> &Declaration {
        self.decl
    }

    fn cgrav(&self) -> Option<CgravRule> {
        Some(Arc::new(|v| Ok(Self::cgrav(v))))
    }
}

const NS: Declaration = Declaration {
    extras_sha256:
        "040ddfecb6db8e1117239486d94de4778d5e9e5cc4c4270be7477401ddbf3c0f",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_cgrav",
        usage: OtherUse::Hook("cgrav"),
        reads: "src/run_star_extras.f90:52, src/other_cgrav.inc:5-48",
    }],
    not_written: &[],
};

#[cfg(test)]
mod tests {
    use super::TovGravity;
    use spyres_next_star::cgrav::CgravView;
    use spyres_next_star::consts::{C_LIGHT, G};

    #[test]
    fn without_pressure_the_factor_is_one_over_one_minus_the_compactness() {
        // r = 4 G m / c^2: 2 G m / (r c^2) = 1/2, so cgrav = 2 G.
        let m = 2.8e33;
        let r = 4.0 * G * m / (C_LIGHT * C_LIGHT);
        let g = TovGravity::cgrav(&CgravView {
            r: &[r, r],
            m: &[m, m],
            rho: &[1.0, 1.0],
            peos: &[0.0, 0.0],
        });
        for v in g {
            assert!((v / (2.0 * G) - 1.0).abs() < 4.0 * f64::EPSILON, "{v}");
        }
    }

    #[test]
    fn the_surface_face_takes_no_pressure_factor_and_inner_faces_the_mean_of_their_cells(
    ) {
        let (r, m) = (1.0e6, 2.8e33);
        let (rho, p) = ([1e5, 3e5], [1e30, 3e30]);
        let g = TovGravity::cgrav(&CgravView {
            r: &[r, r],
            m: &[m, m],
            rho: &rho,
            peos: &p,
        });
        let c2 = C_LIGHT * C_LIGHT;
        let f3 = 1.0 - 2.0 * G * m / (r * c2);
        assert_eq!(g[0].to_bits(), (G * 1.0 * 1.0 / f3).to_bits());
        // Upstream's means: rho = 2e5, P = 2e30.
        let f1 = 1.0 + 2e30 / (2e5 * c2);
        let f2 = 1.0
            + spyres_next_star::consts::FOUR_PI * (r * r * r) * 2e30 / (m * c2);
        assert_eq!(g[1].to_bits(), (G * f1 * f2 / f3).to_bits());
        assert!(g[1] > g[0]);
    }

    #[test]
    fn only_the_three_neutron_star_cases_take_the_hook() {
        for c in ["ns_he", "ns_c", "ns_h"] {
            assert!(TovGravity::for_case(c).is_some());
        }
        assert!(TovGravity::for_case("make_env").is_none());
    }
}
