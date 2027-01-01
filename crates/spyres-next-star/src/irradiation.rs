// SPDX-License-Identifier: GPL-3.0-or-later
//! Irradiation heating (`#2225`): MESA `26.4.1`'s `eval_irradiation_heat`
//! (`star/private/star_utils.f90:1849-1866`), formed on every update of
//! the variables while `irradiation_flux /= 0`
//! (`star/private/hydro_vars.f90:258-266`) and added to the energy row's
//! sources with no partials (`hydro_energy.f90:306`).
//!
//! A flux `F` (erg cm^-2 s^-1) falling on the star is spread evenly by mass
//! through the outer column of `column_depth_for_irradiation` (g cm^-2),
//! that is through the outer mass `4 pi R^2 column_depth` with `R = r(1)`
//! the surface radius of the current iterate (end of step). This is kept on
//! purpose instead of MESA's start-of-step radius lag: on `make_planets` at
//! `log_R = -0.90`, end-radius evaluation is converged at `1x/0.5x/0.25x`
//! (`log_L = -4.455021 / -4.455026 / -4.455026`), whereas a start-of-step
//! lag shifts linearly toward it (`-4.449100 / -4.451932 / -4.453446`;
//! MESA `-4.449088`). Every cell in the column heats at
//! `F / (4 column_depth)` (erg g^-1 s^-1), the cell the column ends in by
//! the fraction of its mass inside. The heat deposited per second is so
//! `pi R^2 F`, the flux through the star's cross-section, which is what
//! MESA's books add as `total_irradiation_heating`
//! (`evolve.f90:1243-1244`).
//!
//! MESA compares fractions of the mass above the centre (`q`, `dq`); here
//! the same tests are made on masses (g), which is the same test times
//! `xmstar`.
//!
//! [`LiveControls`] holds the values that a relax changes from one model to
//! the next (MESA's `relax_irradiation` and `relax_tau_factor` set
//! `s% irradiation_flux`, `s% column_depth_for_irradiation` and
//! `s% tau_factor` in their `check_model`, `relax.f90:1495-1499`,
//! `1865-1868`); the structure and the energy books read them at each
//! step's start when a run has them.

use std::sync::{Arc, Mutex, PoisonError};

use spyres_next_num::{Exact, MathPolicy};

use crate::consts::FOUR_PI;

/// MESA's `irradiation_flux` and `column_depth_for_irradiation`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Irradiation {
    /// `irradiation_flux` (erg cm^-2 s^-1); `0` (MESA's default) is off.
    pub flux: f64,
    /// `column_depth_for_irradiation` (g cm^-2).
    pub column_depth: f64,
}

impl Irradiation {
    /// Whether the heating is formed (`irradiation_flux /= 0`,
    /// `hydro_vars.f90:259`).
    #[must_use]
    #[allow(clippy::float_cmp)]
    pub fn is_on(&self) -> bool {
        self.flux != 0.0
    }

    /// The outer mass the flux heats (g): `4 pi R^2 column_depth`, MESA's
    /// `irradiation_dq` times `xmstar` (`star_utils.f90:1855`).
    #[must_use]
    pub fn heated_mass(&self, r_surf: f64) -> f64 {
        FOUR_PI * r_surf * r_surf * self.column_depth
    }

    /// The heat of a cell (erg g^-1 s^-1) of mass `dm` (g) with `m_above`
    /// (g) of the star above its outer face, under the heated mass
    /// `heated` ([`Self::heated_mass`]): MESA's `eval_irradiation_heat`
    /// (`star_utils.f90:1853-1864`).
    #[must_use]
    pub fn heat(&self, heated: f64, m_above: f64, dm: f64) -> f64 {
        if !self.is_on() || heated <= m_above {
            return 0.0;
        }
        let eps = 0.25 * self.flux / self.column_depth;
        if heated < m_above + dm {
            eps * (heated - m_above) / dm
        } else {
            eps
        }
    }

    /// The heat of every cell (erg g^-1 s^-1), surface first, for cells of
    /// masses `dm` (g) under the surface face at `ln r(1)` (`ln_r_surf`,
    /// ln cm); all zero when off.
    #[must_use]
    pub fn heats(&self, ln_r_surf: f64, dm: &[f64]) -> Vec<f64> {
        if !self.is_on() {
            return vec![0.0; dm.len()];
        }
        let heated = self.heated_mass(Exact::exp(ln_r_surf));
        let mut m_above = 0.0;
        dm.iter()
            .map(|&d| {
                let h = self.heat(heated, m_above, d);
                m_above += d;
                h
            })
            .collect()
    }
}

/// The values a relax changes between models, as MESA's `check_model`
/// changes them on `s` (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveValues {
    /// `tau_factor` of a `T_tau` boundary.
    pub tau_factor: f64,
    /// The irradiation.
    pub irradiation: Irradiation,
    /// The `T(tau)` relation of a `T_tau` boundary when a hook changes it
    /// (a case's `check_model` setting `atm_T_tau_relation`); `None`: the
    /// run's own.
    pub t_tau_relation: Option<crate::surface::TTauRelation>,
    /// The opacity choice of a `T_tau` boundary when a hook changes it (a
    /// case's `check_model` setting `atm_T_tau_opacity`); `None`: the
    /// run's own.
    pub t_tau_opacity: Option<crate::surface::TTauOpacity>,
}

/// A run's [`LiveValues`], shared by the structure, the energy books and
/// the evolve loop that changes them. Two handles are equal when they share
/// the same values.
#[derive(Debug, Clone)]
pub struct LiveControls(Arc<Mutex<LiveValues>>);

impl PartialEq for LiveControls {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl LiveControls {
    /// A new handle holding `values`.
    #[must_use]
    pub fn new(values: LiveValues) -> Self {
        Self(Arc::new(Mutex::new(values)))
    }

    /// The values now.
    #[must_use]
    pub fn get(&self) -> LiveValues {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Changes the values by `f`.
    pub fn update(&self, f: impl FnOnce(&mut LiveValues)) {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_off_when_flux_zero() {
        let irr = Irradiation {
            flux: 0.0,
            column_depth: 1.0,
        };
        assert_eq!(irr.heats(0.0, &[1.0, 2.0]), vec![0.0, 0.0]);
    }

    /// The deposited power is the flux through the cross-section,
    /// `pi R^2 F`, with every cell above the column's end heated at
    /// `F / (4 column_depth)` and the cell it ends in by its fraction
    /// inside. Cell masses and the flux are chosen so that every operation
    /// is exact, so the sum is compared bit for bit.
    #[test]
    fn deposited_power_is_flux_through_cross_section() {
        let irr = Irradiation {
            flux: 4.0,
            column_depth: 1.0,
        };
        // 4 pi R^2 = 5.03 g: inside the third cell (mass above 3 g).
        let r = 0.6327;
        let dm = [1.0, 2.0, 4.0, 8.0];
        let heated = irr.heated_mass(r);
        assert!(heated > 3.0 && heated < 7.0);
        let h = irr.heats(Exact::ln(r), &dm);
        // `heats` takes `exp(ln r)`, which may differ from `r` in its last
        // bit; the oracle uses the same radius.
        let heated = irr.heated_mass(Exact::exp(Exact::ln(r)));
        assert_eq!(h[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(h[1].to_bits(), 1.0_f64.to_bits());
        assert_eq!(h[3].to_bits(), 0.0_f64.to_bits());
        let power: f64 = dm.iter().zip(&h).map(|(d, e)| d * e).sum();
        // pi R^2 F = (4 pi R^2 column_depth) F / (4 column_depth).
        let expected = heated * (0.25 * irr.flux / irr.column_depth);
        assert_eq!(power.to_bits(), expected.to_bits());
    }

    /// A column inside the outer cell heats only that cell, by its
    /// fraction (`star_utils.f90:1859-1860`).
    #[test]
    fn column_inside_outer_cell_heats_it_by_fraction() {
        let irr = Irradiation {
            flux: 8.0,
            column_depth: 2.0,
        };
        let heated = 0.5;
        assert_eq!(irr.heat(heated, 0.0, 2.0), 1.0 * 0.5 / 2.0);
        assert_eq!(irr.heat(heated, 2.0, 2.0), 0.0);
    }

    #[test]
    fn live_handles_share_their_values() {
        let a = LiveControls::new(LiveValues {
            tau_factor: 1.0,
            irradiation: Irradiation::default(),
            t_tau_relation: None,
            t_tau_opacity: None,
        });
        let b = a.clone();
        b.update(|v| v.tau_factor = 10.0);
        assert_eq!(a.get().tau_factor, 10.0);
        assert_eq!(a, b);
        let c = LiveControls::new(a.get());
        assert_ne!(a, c);
    }
}
