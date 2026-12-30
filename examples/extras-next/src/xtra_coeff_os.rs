// SPDX-License-Identifier: GPL-3.0-or-later
//! `1M_pre_ms_to_wd`: overshoot-region mesh refinement
//! (`src/xtra_coeff_os/xtra_coeff_os.inc`, `inlist_xtra_coeff_os`).

use std::sync::Arc;

use spyres_next_engine::micro::NUM_EPS_CATEGORIES;
use spyres_next_star::consts::G;
use spyres_next_star::hooks::{
    Declaration, OtherDecl, OtherMeshDeltaFactorRule, OtherMeshDeltaFactorView,
    OtherUse, StarHooks,
};
use spyres_next_star::mlt::MixClass;

/// Parameters from `1M_pre_ms_to_wd/inlist_xtra_coeff_os`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtraCoeffOs {
    /// Center `he4` below which full refinement applies.
    pub full_on: f64,
    /// Center `he4` above which refinement is turned off.
    pub full_off: f64,
    /// Coefficients `[above_nonburn, below_nonburn, above_h, below_h,
    /// above_he, below_he, above_z, below_z]`.
    pub coef: [f64; 8],
    /// Extra scale heights past the overshoot boundary (same 8 slots).
    pub dist: [f64; 8],
}

impl Default for XtraCoeffOs {
    fn default() -> Self {
        Self {
            full_on: 1.0e-4,
            full_off: 0.1,
            coef: [0.5, 0.25, 0.25, 0.15, 0.25, 0.25, 0.25, 0.25],
            dist: [0.2; 8],
        }
    }
}

impl XtraCoeffOs {
    /// Computes the ramp weight `alfa_os` from central `he4`.
    #[must_use]
    pub fn alpha_os(self, he_cntr: f64) -> f64 {
        if he_cntr >= self.full_off {
            0.0
        } else if he_cntr <= self.full_on {
            1.0
        } else {
            (self.full_off - he_cntr) / (self.full_off - self.full_on)
        }
    }

    /// Picks `(coef, dist)` for a boundary above/below a zone with peak
    /// `(max_eps, eps_h, eps_he)`.
    #[must_use]
    fn choose(
        self,
        above: bool,
        max_eps: f64,
        eps_h: f64,
        eps_he: f64,
    ) -> (f64, f64) {
        let base = if max_eps < 1.0 {
            0
        } else if eps_h > 0.5 * max_eps {
            2
        } else if eps_he > 0.5 * max_eps {
            4
        } else {
            6
        };
        let i = base + usize::from(!above);
        (self.coef[i], self.dist[i])
    }

    /// Applies `other_mesh_delta_coeff_factor` (`xtra_coeff_os.inc:52-258`)
    /// to `view.base_factor`.
    ///
    /// # Errors
    /// Never fails for well-formed views.
    pub fn apply(
        self,
        view: &OtherMeshDeltaFactorView<'_>,
    ) -> Result<Vec<f64>, String> {
        let mut out = view.base_factor.to_vec();
        let nz = view.state.n_zones();
        if nz == 0 || view.mixing_type.len() != nz {
            return Ok(out);
        }
        let he_cntr = view.state.x.get(view.species.he4, nz - 1);
        let alfa_os = self.alpha_os(he_cntr);
        if alfa_os == 0.0 {
            return Ok(out);
        }
        let m_inner = view.state.inner.m;
        let mut m_face = vec![0.0_f64; nz];
        let mut acc = m_inner;
        for k in (0..nz).rev() {
            acc += view.state.dm[k];
            m_face[k] = acc;
        }
        let r: Vec<f64> = view.state.ln_r.iter().map(|v| v.exp()).collect();
        let rho: Vec<f64> = view.state.ln_rho.iter().map(|v| v.exp()).collect();
        let p: Vec<f64> = view.ln_p.iter().map(|v| v.exp()).collect();
        let cats_ok = view.eps_cats.len() == nz * NUM_EPS_CATEGORIES;
        let cat_parts = |k: usize| -> (f64, f64) {
            if !cats_ok {
                return (0.0, 0.0);
            }
            let base = k * NUM_EPS_CATEGORIES;
            let eps_h = view.eps_cats[base] + view.eps_cats[base + 1];
            let eps_he = view.eps_cats[base + 2];
            (eps_h, eps_he)
        };
        // Below convective boundaries (surface -> center).
        let mut in_conv = view.mixing_type[0] == MixClass::Convective;
        let mut max_eps = f64::NEG_INFINITY;
        let mut eps_h = max_eps;
        let mut eps_he = max_eps;
        let mut k = 1usize;
        while k < nz {
            let eps = view.eps_nuc.get(k).copied().unwrap_or(0.0);
            if in_conv {
                if view.mixing_type[k] == MixClass::Convective {
                    if eps > max_eps {
                        max_eps = eps;
                        (eps_h, eps_he) = cat_parts(k);
                    }
                } else {
                    in_conv = false;
                    let (raw_c, dist) =
                        self.choose(false, max_eps, eps_h, eps_he);
                    let coef = raw_c * alfa_os + (1.0 - alfa_os);
                    #[allow(clippy::float_cmp)]
                    if coef > 0.0 && coef != 1.0 {
                        while view.mixing_type[k] == MixClass::Overshoot {
                            if coef < out[k] {
                                out[k] = coef;
                            }
                            if k + 1 == nz {
                                break;
                            }
                            k += 1;
                        }
                        if dist > 0.0 && r[k] > 0.0 && m_face[k] > 0.0 {
                            let grav = G * m_face[k] / (r[k] * r[k]);
                            let hp = p[k] / (rho[k] * grav);
                            let r_extra = (r[k] - dist * hp).max(0.0);
                            loop {
                                if r[k] < r_extra {
                                    break;
                                }
                                if coef < out[k] {
                                    out[k] = coef;
                                }
                                if k + 1 == nz {
                                    break;
                                }
                                k += 1;
                            }
                        }
                    }
                }
            } else if view.mixing_type[k] == MixClass::Convective {
                in_conv = true;
                max_eps = eps;
                (eps_h, eps_he) = cat_parts(k);
            }
            k += 1;
        }
        // Above convective boundaries (center -> surface).
        let mut in_conv = view.mixing_type[nz - 1] == MixClass::Convective;
        max_eps = f64::NEG_INFINITY;
        eps_h = max_eps;
        eps_he = max_eps;
        if nz >= 2 {
            let mut k = nz - 2;
            loop {
                let eps = view.eps_nuc.get(k).copied().unwrap_or(0.0);
                if in_conv {
                    if view.mixing_type[k] == MixClass::Convective {
                        if eps > max_eps {
                            max_eps = eps;
                            (eps_h, eps_he) = cat_parts(k);
                        }
                    } else {
                        in_conv = false;
                        let (raw_c, dist) =
                            self.choose(true, max_eps, eps_h, eps_he);
                        let coef = raw_c * alfa_os + (1.0 - alfa_os);
                        #[allow(clippy::float_cmp)]
                        if coef > 0.0 && coef != 1.0 {
                            while view.mixing_type[k] == MixClass::Overshoot {
                                if coef < out[k] {
                                    out[k] = coef;
                                }
                                if k == 0 {
                                    break;
                                }
                                k -= 1;
                            }
                            if dist > 0.0 && r[k] > 0.0 && m_face[k] > 0.0 {
                                let grav = G * m_face[k] / (r[k] * r[k]);
                                let hp = p[k] / (rho[k] * grav);
                                let r_extra = (r[k] + dist * hp).min(r[0]);
                                loop {
                                    if r[k] > r_extra {
                                        break;
                                    }
                                    if coef < out[k] {
                                        out[k] = coef;
                                    }
                                    if k == 0 {
                                        break;
                                    }
                                    k -= 1;
                                }
                            }
                        }
                    }
                } else if view.mixing_type[k] == MixClass::Convective {
                    in_conv = true;
                    max_eps = eps;
                    (eps_h, eps_he) = cat_parts(k);
                }
                if k == 0 {
                    break;
                }
                k -= 1;
            }
        }
        Ok(out)
    }
}

/// Hook set for `1M_pre_ms_to_wd`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OneSolarPreMsToWd(pub XtraCoeffOs);

impl StarHooks for OneSolarPreMsToWd {
    fn declaration(&self) -> &Declaration {
        &DECL
    }

    fn extra_namelists(&self) -> &'static [&'static str] {
        &["xtra_coeff_os"]
    }

    fn other_mesh_delta_coeff_factor(
        &self,
    ) -> Option<OtherMeshDeltaFactorRule> {
        let cfg = self.0;
        Some(Arc::new(move |view| cfg.apply(view)))
    }
}

const OTHER: &[OtherDecl] = &[OtherDecl {
    name: "use_other_mesh_delta_coeff_factor",
    usage: OtherUse::Hook("other_mesh_delta_coeff_factor"),
    reads: "src/xtra_coeff_os/xtra_coeff_os_controls.inc:4, \
            src/xtra_coeff_os/xtra_coeff_os.inc:52-258",
}];

const DECL: Declaration = Declaration {
    extras_sha256:
        "296eb4438663acb12d64f9329a1ee99ac24b36cdc2c54eb23df83488ca7e6246",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: OTHER,
    not_written: &[],
};

#[cfg(test)]
mod tests {
    use super::{OtherMeshDeltaFactorView, XtraCoeffOs};
    use spyres_next_engine::state::{SpeciesMajor, State};
    use spyres_next_star::mlt::MixClass;
    use spyres_next_star::species::Species;

    #[test]
    fn xtra_coeff_os_ramps_alpha_and_refines_overshoot_region() {
        let cfg = XtraCoeffOs::default();
        assert_eq!(cfg.alpha_os(0.2), 0.0);
        assert_eq!(cfg.alpha_os(0.0), 1.0);
        assert!((cfg.alpha_os(0.05) - 0.5005005005005005).abs() < 1e-12);

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let nz = 6usize;
        let mut x = SpeciesMajor::zeros(sp.n(), nz);
        let he4 = sp.he4;
        x.set(he4, nz - 1, 0.0); // alfa_os == 1.0
        let state = State {
            ln_rho: vec![0.0; nz],
            ln_t: vec![16.0; nz],
            ln_r: vec![
                6.0e10_f64.ln(),
                5.0e10_f64.ln(),
                4.0e10_f64.ln(),
                3.0e10_f64.ln(),
                2.0e10_f64.ln(),
                1.0e10_f64.ln(),
            ],
            lum: vec![1.0e33; nz],
            dm: vec![1.0e32; nz],
            u: None,
            vel: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            fields: Vec::new(),
            inner: spyres_next_engine::state::InnerBoundary::default(),
        };
        let mix = [
            MixClass::None,
            MixClass::None,
            MixClass::Overshoot,
            MixClass::Convective,
            MixClass::Convective,
            MixClass::Convective,
        ];
        let base = vec![1.0; nz];
        let view = OtherMeshDeltaFactorView {
            state: &state,
            species: &sp,
            mixing_type: &mix,
            ln_p: &[1.0_f64; 6],
            eps_nuc: &[0.0; 6],
            eps_cats: &[],
            base_factor: &base,
        };
        let out = cfg.apply(&view).expect("apply");
        // Non-burning above convective core -> coef = 0.5 at overshoot cell 2.
        assert_eq!(out[2], 0.5);
        assert_eq!(out[0], 1.0);
    }
}
