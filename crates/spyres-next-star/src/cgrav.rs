// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `other_cgrav`: a gravitational constant per face.
//!
//! MESA keeps `s% cgrav(1:nz)`, by default `standard_cgrav` at every face,
//! and with `use_other_cgrav` lets the case's routine fill it
//! (`star/private/hydro_vars.f90:763-776`). It is set in
//! `set_hydro_vars` after the microphysics (`:525`), so the routine may
//! read `Peos`, at every update of the variables outside the solver; the
//! solver skips it (`skip_other_cgrav`, `solver_support.f90:837`), so
//! within a try the array is a constant of the try's start state, without
//! partials. `cgrav(k)` is read at face `k` wherever MESA writes gravity:
//! the momentum equation (`hydro_momentum.f90`), the mixing-length theory
//! (`turb_support.f90`), the surface (`hydro_vars.f90:963, 994`,
//! `hydro_eqns.f90:860`), the scale heights (`star_utils.f90:1722-1767`)
//! and the potential energy (`star_utils.f90:2232-2268`).
//!
//! Here a case's rule ([`CgravRule`], from
//! [`crate::hooks::StarHooks::cgrav`]) is evaluated on a try's start state
//! ([`profile`]) and held through the iterations, as upstream does. Without
//! a rule every reader takes [`crate::consts::G`], in the same positions of
//! the same products, so a run without one is unchanged bit for bit.

use std::sync::{Arc, Mutex};

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

/// What a rule sees: one entry per cell or face, surface first.
#[derive(Debug, Clone, Copy)]
pub struct CgravView<'a> {
    /// Radius of the outer face of each cell (cm; MESA's `r(k)`).
    pub r: &'a [f64],
    /// Mass inside the outer face of each cell, the inner boundary's mass
    /// included (g; MESA's `m(k)`).
    pub m: &'a [f64],
    /// Density of each cell (g cm^-3; MESA's `rho(k)`).
    pub rho: &'a [f64],
    /// Equation-of-state pressure of each cell (dyn cm^-2; MESA's
    /// `Peos(k)`).
    pub peos: &'a [f64],
}

/// A case's `other_cgrav`: the gravitational constant of the outer face of
/// each cell (cm^3 g^-1 s^-2; MESA's `cgrav(k)`), from a [`CgravView`].
/// `Err`: the try fails with the text.
pub type CgravRule =
    Arc<dyn Fn(&CgravView<'_>) -> Result<Vec<f64>, String> + Send + Sync>;

/// A [`CgravRule`] held in the settings, with the profile it gave last
/// ([`Self::held`]), shared by every clone; two are equal when they share
/// the same rule.
#[derive(Clone)]
pub struct Cgrav {
    rule: CgravRule,
    held: Arc<Mutex<Vec<f64>>>,
}

impl std::fmt::Debug for Cgrav {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Cgrav(case rule)")
    }
}

impl PartialEq for Cgrav {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rule, &other.rule)
    }
}

impl Cgrav {
    /// The settings' handle of `rule`, with nothing formed yet.
    #[must_use]
    pub fn new(rule: CgravRule) -> Self {
        Self {
            rule,
            held: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// The profile [`Self::profile`] gave last, on any clone: MESA's
    /// `cgrav` array as it stands between two updates of the variables,
    /// which the mesh's energy balance and the energy check read by cell
    /// index (`adjust_mesh.f90:129`, `mesh_adjust.f90:1465`). Empty before
    /// the first.
    #[must_use]
    pub fn held(&self) -> Vec<f64> {
        self.held.lock().map_or_else(|_| Vec::new(), |g| g.clone())
    }

    /// [`Self::evaluate`], held for the mesh and the energy balance
    /// ([`Self::held`]): the structure's profile of the try.
    ///
    /// # Errors
    /// As [`Self::evaluate`].
    pub fn profile(
        &self,
        state: &State,
        ln_peos: &[f64],
    ) -> Result<Vec<f64>, String> {
        let g = self.evaluate(state, ln_peos)?;
        g.clone_into(
            &mut *self
                .held
                .lock()
                .map_err(|_| "other_cgrav: poisoned lock".to_owned())?,
        );
        Ok(g)
    }

    /// The rule's value at each face of `state`, with the cells'
    /// equation-of-state `ln P` in `ln_peos`.
    ///
    /// # Errors
    /// The rule's own error; `ln_peos` of the wrong length; a result that
    /// is not one value per cell, each finite and positive (MESA's
    /// routines stop on a bad value, as the test suite's do).
    pub fn evaluate(
        &self,
        state: &State,
        ln_peos: &[f64],
    ) -> Result<Vec<f64>, String> {
        let nz = state.n_zones();
        if ln_peos.len() != nz {
            return Err(format!(
                "other_cgrav: {} pressures for {nz} cells",
                ln_peos.len()
            ));
        }
        let r: Vec<f64> = state.ln_r.iter().map(|v| Exact::exp(*v)).collect();
        let m = crate::rotation::enclosed_masses(state);
        let rho: Vec<f64> =
            state.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
        let peos: Vec<f64> = ln_peos.iter().map(|v| Exact::exp(*v)).collect();
        let g = (self.rule)(&CgravView {
            r: &r,
            m: &m,
            rho: &rho,
            peos: &peos,
        })?;
        check(&g, nz)?;
        Ok(g)
    }
}

/// Checks a rule's result: `nz` values, each finite and positive.
///
/// # Errors
/// Naming the first bad face.
pub fn check(g: &[f64], nz: usize) -> Result<(), String> {
    if g.len() != nz {
        return Err(format!("other_cgrav: {} values for {nz} faces", g.len()));
    }
    if let Some((k, v)) = g
        .iter()
        .enumerate()
        .find(|(_, v)| !(v.is_finite() && **v > 0.0))
    {
        return Err(format!(
            "other_cgrav: cgrav {v:e} at face {k} is not finite and positive"
        ));
    }
    Ok(())
}

/// The value of `profile` at face `k`, [`crate::consts::G`] when there is
/// no profile (empty).
#[inline]
#[must_use]
pub fn at(profile: &[f64], k: usize) -> f64 {
    if profile.is_empty() {
        crate::consts::G
    } else {
        profile[k]
    }
}

#[cfg(test)]
mod tests {
    use super::{at, check, Cgrav, CgravView};
    use crate::consts::G;
    use std::sync::Arc;

    #[test]
    fn an_empty_profile_reads_the_standard_constant_at_every_face() {
        assert_eq!(at(&[], 0).to_bits(), G.to_bits());
        assert_eq!(at(&[], 7).to_bits(), G.to_bits());
        assert_eq!(at(&[1.0, 2.0], 1).to_bits(), 2.0_f64.to_bits());
    }

    #[test]
    fn a_result_of_the_wrong_length_or_with_a_bad_value_is_refused() {
        assert!(check(&[1.0, 2.0], 2).is_ok());
        assert!(check(&[1.0], 2).is_err());
        assert!(check(&[1.0, 0.0], 2).is_err());
        assert!(check(&[1.0, f64::NAN], 2).is_err());
        assert!(check(&[f64::INFINITY, 1.0], 2).is_err());
    }

    /// A face (T = 1e7 K, rho = 10 g cm^-3) with gravitational constant
    /// `cgrav`.
    fn face(
        cgrav: f64,
    ) -> crate::mlt::FaceIn<spyres_next_num::Plain<spyres_next_num::Exact>>
    {
        let c = spyres_next_num::Plain::new;
        crate::mlt::FaceIn {
            t: c(1e7),
            rho: c(10.0),
            p: c(1e17),
            kap: c(1.0),
            cp: c(3e8),
            grad_ad: c(0.4),
            chi_rho: c(1.0),
            chi_t: c(1.0),
            m: 1e33,
            r: c(1e10),
            lum: c(1e34),
            gradr_factor: 1.0,
            starspot: None,
            thermo: None,
            cgrav,
        }
    }

    #[test]
    fn twice_the_gravitational_constant_halves_the_radiative_gradient_exactly()
    {
        use spyres_next_num::Real;
        // `grad_rad = 3 kap L P / (16 pi a c cgrav m T^4)`: doubling
        // `cgrav` doubles the constant's denominator exactly, so the
        // gradient halves bit for bit; `H_P = P / (rho cgrav m / r^2)`
        // (below `sqrt(P / cgrav) / rho` here) halves too.
        let (a, b) = (
            crate::mlt::mlt(&face(G), 1.6),
            crate::mlt::mlt(&face(2.0 * G), 1.6),
        );
        assert_eq!(
            b.grad_rad.val().to_bits(),
            (0.5 * a.grad_rad.val()).to_bits()
        );
        assert_eq!(b.h_p.val().to_bits(), (0.5 * a.h_p.val()).to_bits());
    }

    #[test]
    fn twice_the_gravitational_constant_doubles_the_t_tau_surface_pressure() {
        use spyres_next_num::Real;
        let s = crate::surface::TTau {
            relation: crate::surface::TTauRelation::Eddington,
            opacity: crate::surface::TTauOpacity::Fixed,
            pextra_factor: 0.0,
            tau_factor: 100.0,
            tau_base: crate::surface::TTauRelation::Eddington.tau_base(),
            surface_no_mixing: false,
        };
        let c = spyres_next_num::Plain::<spyres_next_num::Exact>::new;
        let pt = |g: f64| {
            crate::surface::t_tau_fixed_cgrav(
                &s,
                s.tau_surf(),
                c(1e34),
                c(1e6),
                (2.8e33, g),
                c(0.2),
                1.0,
            )
            .expect("surface point")
        };
        let (a, b) = (pt(G), pt(2.0 * G));
        // `P = tau cgrav m / (r^2 kap)` without `Pextra`: twice, so
        // `ln P` moves by `ln 2` to the rounding of the two logarithms.
        let d = b.ln_p.val() - a.ln_p.val() - std::f64::consts::LN_2;
        assert!(d.abs() < 1e-14, "{d:e}");
        assert_eq!(b.ln_t.val().to_bits(), a.ln_t.val().to_bits());
        // The standard entry is the standard constant, bit for bit.
        let std = crate::surface::t_tau_fixed_at(
            &s,
            s.tau_surf(),
            c(1e34),
            c(1e6),
            2.8e33,
            c(0.2),
            1.0,
        )
        .expect("surface point");
        assert_eq!(std.ln_p.val().to_bits(), a.ln_p.val().to_bits());
    }

    #[test]
    fn the_cell_potential_energy_takes_each_faces_constant() {
        // Two cells of 1 g above a 1 g core of radius 1 cm, faces at 2 and
        // 1.5 cm (ln r), with cgrav 3 at the outer face and 5 at the
        // inner: pe_0 = -(3 * 3 / 2 + 5 * 2 / 1.5) / 2 and
        // pe_1 = -(5 * 2 / 1.5 + 5 * 1 / 1) / 2, the core's term at
        // `cgrav(nz)` (`star_utils.f90:2247-2268`).
        let ln_r = [2.0_f64.ln(), 1.5_f64.ln()];
        let pe = crate::physics::cell_specific_pe_cgrav(
            &[1.0, 1.0],
            &ln_r,
            (1.0, 1.0),
            &[3.0, 5.0],
        );
        let want = [
            -0.5 * (3.0 * 3.0 / 2.0 + 5.0 * 2.0 / 1.5),
            -0.5 * (5.0 * 2.0 / 1.5 + 5.0 * 1.0 / 1.0),
        ];
        for (g, w) in pe.iter().zip(want) {
            assert!((g / w - 1.0).abs() < 4.0 * f64::EPSILON, "{g} {w}");
        }
        // Without a profile, the standard form, unchanged.
        let a =
            crate::physics::cell_specific_pe(&[1.0, 1.0], &ln_r, (1.0, 1.0));
        let b = crate::physics::cell_specific_pe_cgrav(
            &[1.0, 1.0],
            &ln_r,
            (1.0, 1.0),
            &[],
        );
        assert_eq!(a, b);
    }

    #[test]
    fn rules_are_equal_only_when_they_are_the_same_rule() {
        let f = |v: &CgravView<'_>| Ok(vec![G; v.r.len()]);
        let a = Cgrav::new(Arc::new(f));
        let b = a.clone();
        let c = Cgrav::new(Arc::new(f));
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn constant_cgrav_scales_grav_energy_and_brunt_n2_and_empty_matches_g() {
        use spyres_next_num::Exact;
        let dm = [2.0, 4.0, 6.0];
        let ln_r = [10.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()];
        let ln_rho = [1.0_f64.ln(), 2.0_f64.ln(), 4.0_f64.ln()];
        let ln_p = [10.0_f64.ln(), 20.0_f64.ln(), 40.0_f64.ln()];
        let chi_t = [1.0, 1.5, 2.0];
        let chi_rho = [1.0, 1.0, 1.0];
        let brunt_b = [0.9, 0.25, -0.5];
        let c = 2.0;
        let scaled = [c * G; 3];

        // Empty `cgrav` matches the bare-`G` helpers bit-for-bit.
        let eg0 = crate::physics::grav_energy(&dm, &ln_r, 1.0);
        let eg_empty = crate::physics::grav_energy_cgrav(&dm, &ln_r, 1.0, &[]);
        assert_eq!(eg0.to_bits(), eg_empty.to_bits());
        let eg_scaled =
            crate::physics::grav_energy_cgrav(&dm, &ln_r, 1.0, &scaled);
        assert!(
            ((eg_scaled - c * eg0) / (c * eg0)).abs() <= 4.0 * f64::EPSILON,
            "eg_scaled={eg_scaled:e} c*eg0={:e}",
            c * eg0
        );

        let n2_0 = crate::ledoux_term::scale_brunt_b_to_n2_slices::<Exact>(
            &dm, 1.0, &ln_r, &ln_rho, &ln_p, &chi_t, &chi_rho, &brunt_b,
        );
        let n2_empty =
            crate::ledoux_term::scale_brunt_b_to_n2_slices_cgrav::<Exact>(
                &dm,
                1.0,
                &ln_r,
                &ln_rho,
                &ln_p,
                &chi_t,
                &chi_rho,
                &brunt_b,
                &[],
            );
        for (a, b) in n2_0.iter().zip(&n2_empty) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let n2_scaled =
            crate::ledoux_term::scale_brunt_b_to_n2_slices_cgrav::<Exact>(
                &dm, 1.0, &ln_r, &ln_rho, &ln_p, &chi_t, &chi_rho, &brunt_b,
                &scaled,
            );
        assert_eq!(n2_scaled[0], 0.0);
        for k in 1..3 {
            let want = c * c * n2_0[k];
            assert!(
                ((n2_scaled[k] - want) / want).abs() <= 8.0 * f64::EPSILON,
                "k={k} got={:e} want={want:e}",
                n2_scaled[k]
            );
        }
    }

    #[test]
    fn force_pe_gr_face_drop_matches_exact_log_potential() {
        use crate::consts::{C_LIGHT, M_SUN};
        let m_c = 1.4 * M_SUN;
        let r_c = 1.0e6_f64;
        let c2 = C_LIGHT * C_LIGHT;
        let gr_cgrav = |r: f64| G / (1.0 - 2.0 * G * m_c / (r * c2));
        let gr_phi = |r: f64| 0.5 * c2 * (1.0 - 2.0 * G * m_c / (r * c2)).ln();

        // Real step drop `dr/r = 1e-3` on a neutron-star envelope (`m >> dm`).
        let r0 = 1.001e6_f64;
        let r1 = 1.000e6_f64;
        let dm = [1.0e18_f64, 1.0e18];
        let ln_r_a = [r0.ln(), r_c.ln()];
        let ln_r_b = [r1.ln(), r_c.ln()];
        let g_a = [gr_cgrav(r0), gr_cgrav(r_c)];
        let g_b = [gr_cgrav(r1), gr_cgrav(r_c)];

        // Two adjacent cells spanning `r0 -> r1` inside one profile.
        let r_mid = 0.5 * (r0 + r1);
        let dm_col = [1.0e18_f64, 1.0e18, 1.0e18];
        let ln_r_col = [r0.ln(), r_mid.ln(), r1.ln()];
        let g_col = [gr_cgrav(r0), gr_cgrav(r_mid), gr_cgrav(r1)];
        let pe = crate::physics::cell_force_pe_cgrav(
            &dm_col,
            &ln_r_col,
            (m_c, r_c),
            &g_col,
            true,
        );
        // Cell 0 midpoint sits between `(r0, r_mid)`, cell 1 between
        // `(r_mid, r1)`. Exact analytic GR drop across half-intervals:
        let exact = 0.5 * (gr_phi(r0) + gr_phi(r_mid))
            - 0.5 * (gr_phi(r_mid) + gr_phi(r1));
        let got = pe[0] - pe[1];
        let rel = ((got - exact) / exact).abs();
        assert!(
            rel < 1.0e-6,
            "GR force PE drop rel={rel:.3e} got={got:.12e} exact={exact:.12e}"
        );

        // Pointwise `-cgrav * m / r` fails by a large factor due to `-m/r dg`.
        let pe_pt = crate::physics::cell_specific_pe_cgrav(
            &dm_col,
            &ln_r_col,
            (m_c, r_c),
            &g_col,
        );
        let rel_pt = (((pe_pt[0] - pe_pt[1]) - exact) / exact).abs();
        assert!(
            rel_pt > 0.1,
            "expected pointwise GR mismatch > 10%, got {rel_pt:.3e}"
        );

        // Also check face moved in time (`r0 -> r1`) with `anchor_inner = true`
        // and a shifted inner-boundary `cgrav[n - 1]` so the anchor cancels
        // identically without injecting `-(m_c / r_c) * dcgrav[n - 1]`.
        let g_a_shift = [gr_cgrav(r0), gr_cgrav(r_c)];
        let g_b_shift = [gr_cgrav(r1), 1.01 * gr_cgrav(r_c)];
        let pe_a = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r_a,
            (m_c, r_c),
            &g_a_shift,
            true,
        );
        let pe_b = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r_b,
            (m_c, r_c),
            &g_b_shift,
            true,
        );
        let pe_a_f = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r_a,
            (m_c, r_c),
            &g_a,
            false,
        );
        let pe_b_f = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r_b,
            (m_c, r_c),
            &g_b,
            false,
        );
        let got_t = pe_a_f[0] - pe_b_f[0];
        let exact_t = 0.5 * (gr_phi(r0) - gr_phi(r1));
        let rel_t = ((got_t - exact_t) / exact_t).abs();
        assert!(
            rel_t < 1.0e-6,
            "GR time-drop rel={rel_t:.3e} got={got_t:.12e} exact={exact_t:.12e}"
        );
        let got_anchor_shift = pe_a[0] - pe_b[0];
        let rel_anchor =
            ((got_anchor_shift - pe_a_f[0] + pe_b_f[0]).abs()) / exact_t.abs();
        // Only the tiny `dm / m_c` midpoint weight on `g[n - 1]` changes
        // (~1e-14), never the `-(m_c / r_c) * 0.01 * g_c` anchor term (~13x).
        assert!(
            rel_anchor < 1.0e-10,
            "inner cgrav shift leaked anchor offset: rel_anchor={rel_anchor:.3e}"
        );
    }

    #[test]
    fn force_pe_closed_column_ledger_sums_to_rounding() {
        use crate::consts::{C_LIGHT, M_SUN};
        let m_c = 1.4 * M_SUN;
        let r_c = 1.0e6_f64;
        let c2 = C_LIGHT * C_LIGHT;
        let gr_cgrav = |r: f64| G / (1.0 - 2.0 * G * m_c / (r * c2));

        let nz = 32_usize;
        let dm = vec![1.0e19_f64; nz];
        let rs: Vec<f64> = (0..nz)
            .map(|k| r_c + 5.0e4 * (nz - k) as f64 / nz as f64)
            .collect();
        let ln_r: Vec<f64> = rs.iter().map(|r| r.ln()).collect();
        let g: Vec<f64> = rs.iter().map(|&r| gr_cgrav(r)).collect();

        let pe = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r,
            (m_c, r_c),
            &g,
            true,
        );
        let e = vec![0.0_f64; nz];
        let prof = crate::eps_mdot::total_energy_profile_cgrav(
            &dm,
            &ln_r,
            &e,
            None,
            ((m_c, r_c), &g),
        )
        .expect("profile");
        // Equal-`dm` telescoping sum of `dm * (pe[k] - pe[k+1])` closes to
        // rounding against `prof[0] - prof[nz-1]`.
        let step_sum: f64 =
            (0..nz - 1).map(|k| dm[k] * (pe[k] - pe[k + 1])).sum();
        let end_diff = prof[0] - prof[nz - 1];
        assert!(
            ((step_sum - end_diff) / end_diff.abs()).abs() <= 1.0e-14,
            "step_sum={step_sum:.15e} end_diff={end_diff:.15e}"
        );

        // With `anchor_inner = true`, adding surface mass leaves fixed-mass
        // cells below unchanged bit-for-bit when `cgrav` is held.
        let mut dm2 = dm.clone();
        dm2[0] += 5.0e19;
        let pe2 = crate::physics::cell_force_pe_cgrav(
            &dm2,
            &ln_r,
            (m_c, r_c),
            &g,
            true,
        );
        for k in 1..nz {
            assert_eq!(pe[k].to_bits(), pe2[k].to_bits(), "cell {k} drifted");
        }
    }

    #[test]
    fn constant_g_hook_and_no_hook_give_identical_bits() {
        let dm = [2.0, 4.0, 6.0];
        let ln_r = [10.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()];
        let e = [1.0e15, 2.0e15, 3.0e15];
        let cg = [G; 3];

        let pe_none = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r,
            (1.0, 1.0),
            &[],
            true,
        );
        let pe_g = crate::physics::cell_force_pe_cgrav(
            &dm,
            &ln_r,
            (1.0, 1.0),
            &cg,
            true,
        );
        for (a, b) in pe_none.iter().zip(&pe_g) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let p_none = crate::eps_mdot::total_energy_profile_cgrav(
            &dm,
            &ln_r,
            &e,
            None,
            ((1.0, 1.0), &[]),
        )
        .expect("empty");
        let p_g = crate::eps_mdot::total_energy_profile_cgrav(
            &dm,
            &ln_r,
            &e,
            None,
            ((1.0, 1.0), &cg),
        )
        .expect("const G");
        for (a, b) in p_none.iter().zip(&p_g) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let bdf = crate::physics::Bdf2Terms {
            a: 1.5,
            b: 0.5,
            de: vec![1.0, 2.0, 3.0],
            r_prev: vec![9.5, 7.5, 4.5],
        };
        let r0 = [10.0, 8.0, 5.0];
        assert_eq!(
            bdf.held_change_cgrav(&dm, &r0, 1.0, &[]).to_bits(),
            bdf.held_change_cgrav(&dm, &r0, 1.0, &cg).to_bits()
        );
    }
}
