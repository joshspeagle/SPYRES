// SPDX-License-Identifier: GPL-3.0-or-later
//! The photosphere inside the model and the optical depth of each face,
//! for a `T_tau` boundary whose surface face lies above the photosphere
//! (`tau_factor < 1`), and MESA's `use_T_tau_gradr_factor`.
//!
//! MESA puts the surface face at `tau_surf = tau_factor * tau_base`
//! (`star/private/hydro_vars.f90:829`). With `tau_factor >= 1` the
//! photosphere is that face; below 1 it is where the optical depth,
//! summed inward from `tau_surf` over `dm kap / (4 pi rmid^2)`, reaches
//! `tau_base` (`get_phot_info`, `star/private/star_utils.f90:1128-1207`).
//! Its radius sets `Teff` (`set_phot_info`, `:1094-1106`), which the
//! atmosphere, the history and the stopping conditions read.
//!
//! With `use_T_tau_gradr_factor` the radiative gradient of each face is
//! multiplied by `1 + q'(tau)` of the `T(tau)` relation at the face's
//! optical depth (`hydro_vars.f90:586-597`, MESA's `get_tau`,
//! `star_utils.f90:871-902`), so that the radiative zone above the
//! photosphere follows the relation.

use std::sync::Arc;

use spyres_const::{ONE_THIRD, PI4};
use spyres_next_num::MathPolicy;

use crate::surface::TTauRelation;

/// The photosphere: its radius (cm) and mass coordinate (g), and the cell
/// it lies in (0-based; the surface cell when the photosphere is the
/// surface face).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Photosphere {
    /// Radius (cm).
    pub r: f64,
    /// Mass inside it (g).
    pub m: f64,
    /// The cell it lies in.
    pub k: usize,
}

/// MESA's photosphere (`get_phot_info`, `star_utils.f90:1128-1207`) for a
/// surface face at `tau_surf = tau_factor * tau_base`: the surface face
/// when `tau_factor >= 1`; otherwise inside the first cell whose outer
/// optical depth plus its own `dtau = dm kap / (4 pi rmid^2)` reaches
/// `tau_base`, with `r^3` and `m` interpolated linearly in `tau` across the
/// cell; the inner boundary when no cell reaches it.
///
/// `r` are the face radii (cm), `m` the masses inside each face (g), `dm`
/// the cell masses (g), `kap` the cell opacities (cm^2 g^-1) and `rmid`
/// the cell middles by volume (cm), surface first (`nz` each);
/// `(r_center, m_center)` the inner boundary's.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn photosphere<P: MathPolicy>(
    r: &[f64],
    m: &[f64],
    dm: &[f64],
    kap: &[f64],
    rmid: &[f64],
    (tau_factor, tau_base): (f64, f64),
    (r_center, m_center): (f64, f64),
) -> Photosphere {
    let nz = r.len();
    if tau_factor >= 1.0 || nz == 0 {
        return Photosphere {
            r: r.first().copied().unwrap_or(r_center),
            m: m.first().copied().unwrap_or(m_center),
            k: 0,
        };
    }
    let tau_phot = tau_base;
    let mut tau00 = tau_factor * tau_base;
    for k in 0..nz.saturating_sub(1) {
        let dtau = dm[k] * kap[k] / (PI4 * rmid[k] * rmid[k]);
        let tau_in = tau00 + dtau;
        if tau_in >= tau_phot && dtau > 0.0 {
            // MESA's order: `(tau_phot - tau00) / dtau` after each product.
            let r_out3 = r[k] * r[k] * r[k];
            let r_in3 = r[k + 1] * r[k + 1] * r[k + 1];
            let r3 = r_out3 + (r_in3 - r_out3) * (tau_phot - tau00) / dtau;
            return Photosphere {
                r: P::pow(r3, ONE_THIRD),
                m: m[k] - dm[k] * (tau_phot - tau00) / dtau,
                k,
            };
        }
        tau00 = tau_in;
    }
    Photosphere {
        r: r_center,
        m: m_center,
        k: nz - 1,
    }
}

/// MESA's `gradr_factor` of `use_T_tau_gradr_factor` at each face: `1 +
/// q'(tau)` of `relation` at the face's optical depth `tau` (`nz`, surface
/// first, MESA's `s% tau`, [`crate::rotation_hook::tau_faces`];
/// `hydro_vars.f90:588-596`).
#[must_use]
pub fn t_tau_gradr_factors<P: MathPolicy>(
    relation: TTauRelation,
    tau: &[f64],
) -> Vec<f64> {
    tau.iter()
        .map(|t| 1.0 + relation.dq_dtau::<P>(*t))
        .collect()
}

/// What a `T_tau` boundary needs of the photosphere and the optical
/// depth on a state: the photosphere's radius over the surface radius
/// (`r_phot / r(1)`, 1 with `tau_factor >= 1`) and, with
/// `use_T_tau_gradr_factor`, the factor on each face's radiative gradient
/// (empty without).
#[derive(Debug, Clone, PartialEq)]
pub struct PhotProfile {
    /// `r_phot / r(1)`.
    pub ratio: f64,
    /// `1 + q'(tau)` per face (`nz`, surface first; empty: off).
    pub gradr: Vec<f64>,
}

/// [`PhotProfile`] of `state` with cell opacities `kap` (cm^2 g^-1, `nz`)
/// under a `T_tau` boundary with `relation`, `tau_factor`, MESA's
/// `tau_base` ([`crate::surface::TTau::tau_base`]) and
/// `use_T_tau_gradr_factor = gradr`.
///
/// # Errors
/// A non-finite optical depth (MESA's `get_tau` `ierr`).
pub fn phot_profile<P: MathPolicy>(
    state: &spyres_next_engine::state::State,
    kap: &[f64],
    relation: TTauRelation,
    (tau_factor, tau_base): (f64, f64),
    gradr: bool,
) -> Result<PhotProfile, String> {
    let nz = state.n_zones();
    if kap.len() != nz {
        return Err(format!(
            "photosphere: {} opacities for {nz} cells",
            kap.len()
        ));
    }
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rmid = crate::rotation_hook::rmid::<P>(&r, state.inner.r);
    let ratio = if tau_factor >= 1.0 || nz == 0 {
        1.0
    } else {
        let m = crate::rotation::enclosed_masses(state);
        let ph = photosphere::<P>(
            &r,
            &m,
            &state.dm,
            kap,
            &rmid,
            (tau_factor, tau_base),
            (state.inner.r, state.inner.m),
        );
        ph.r / r[0]
    };
    let gradr = if gradr {
        let tau = crate::rotation_hook::tau_faces(
            &rmid,
            &state.dm,
            kap,
            tau_factor * tau_base,
        )?;
        t_tau_gradr_factors::<P>(relation, &tau)
    } else {
        Vec::new()
    };
    Ok(PhotProfile { ratio, gradr })
}

/// MESA's `s% tau` of `state` (`nz`, surface first; `get_tau`,
/// `star_utils.f90:871-902`) with cell opacities `kap` under a `T_tau`
/// boundary with `tau_factor` and MESA's `tau_base`
/// ([`crate::surface::TTau::tau_base`]).
///
/// # Errors
/// A non-finite optical depth.
pub fn tau<P: MathPolicy>(
    state: &spyres_next_engine::state::State,
    kap: &[f64],
    (tau_factor, tau_base): (f64, f64),
) -> Result<Vec<f64>, String> {
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rmid = crate::rotation_hook::rmid::<P>(&r, state.inner.r);
    crate::rotation_hook::tau_faces(
        &rmid,
        &state.dm,
        kap,
        tau_factor * tau_base,
    )
}

/// MESA's `Teff` of `state` (K) with cell opacities `kap` under a
/// `T_tau` boundary with `tau_factor` and `tau_base` (as [`tau`]): the
/// black-body
/// temperature of `max(1, L(1))` at the photosphere's radius
/// (`set_phot_info`, `star_utils.f90:1094-1106`; `atm_black_body_T`,
/// `atm/public/atm_lib.f90:86-91`; MESA's `get_phot_info` keeps the
/// surface `L` even inside the model, `star_utils.f90:1185-1186`).
#[must_use]
pub fn teff<P: MathPolicy>(
    state: &spyres_next_engine::state::State,
    kap: &[f64],
    (tau_factor, tau_base): (f64, f64),
) -> f64 {
    teff_and_l::<P>(state, kap, (tau_factor, tau_base)).0
}

/// [`teff`] (K) with MESA's `L_phot` (erg s^-1, `photosphere_L` before its
/// division by `Lsun`, `star_utils.f90:1107-1110`): `L(1)` where the
/// photosphere is found, the inner boundary's `L` where it is not.
#[must_use]
pub fn teff_and_l<P: MathPolicy>(
    state: &spyres_next_engine::state::State,
    kap: &[f64],
    (tau_factor, tau_base): (f64, f64),
) -> (f64, f64) {
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rmid = crate::rotation_hook::rmid::<P>(&r, state.inner.r);
    let m = crate::rotation::enclosed_masses(state);
    let ph = photosphere::<P>(
        &r,
        &m,
        &state.dm,
        kap,
        &rmid,
        (tau_factor, tau_base),
        (state.inner.r, state.inner.m),
    );
    // `max(1, L(1))` where the photosphere is found, `max(1, L_center)`
    // where it is not (`star_utils.f90:1149, 1186, 1203`).
    let not_found = tau_factor < 1.0 && ph.k + 1 == state.n_zones();
    let l = if not_found {
        state.inner.l
    } else {
        state.lum.first().copied().unwrap_or(0.0)
    };
    let teff = P::pow(
        l.max(1.0)
            / (4.0 * crate::consts::PI * ph.r * ph.r * crate::consts::SIGMA_SB),
        0.25,
    );
    (teff, l)
}

/// MESA's `Teff` and `L_phot` of any state of a run with a `T_tau`
/// boundary, for the timestep limits and the stopping conditions: the
/// opacities of the state's cells come from the run's opacity, as the
/// history row's do ([`crate::run::Micro::evaluate`]).
#[derive(Debug, Clone)]
pub struct PhotTeff {
    /// The run's opacity.
    pub kap: spyres_next_micro::OracleKap,
    /// The network's species, for `abar` and `zbar`.
    pub species: Arc<crate::species::Species>,
    /// `tau_factor` of the boundary at the start.
    pub tau_factor: f64,
    /// MESA's `tau_base` ([`crate::surface::TTau::tau_base`]).
    pub tau_base: f64,
    /// The run's live values, when a hook or relax changes `tau_factor`.
    pub live: Option<crate::irradiation::LiveControls>,
}

impl PhotTeff {
    /// The handle of a run with boundary `surface`; `None` when the
    /// photosphere is always the surface face (no `T_tau` boundary, or
    /// `tau_factor >= 1` with no live values that could lower it).
    #[must_use]
    pub fn of_run(
        surface: &crate::surface::Surface,
        live: Option<&crate::irradiation::LiveControls>,
        kap: &spyres_next_micro::OracleKap,
        species: &Arc<crate::species::Species>,
    ) -> Option<Self> {
        let crate::surface::Surface::TTau(s) = surface else {
            return None;
        };
        (s.tau_factor < 1.0 || live.is_some()).then(|| Self {
            kap: kap.clone(),
            species: Arc::clone(species),
            tau_factor: s.tau_factor,
            tau_base: s.tau_base,
            live: live.cloned(),
        })
    }

    /// `(Teff, L_phot)` (K, erg s^-1) of `state` ([`teff_and_l`]) at the
    /// `tau_factor` now; `None` when that is at least 1, where both are
    /// the surface face's.
    ///
    /// # Errors
    /// When the opacity of a cell cannot be evaluated.
    pub fn of(
        &self,
        state: &spyres_next_engine::state::State,
    ) -> Result<Option<(f64, f64)>, String> {
        use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
        let tau_factor = self
            .live
            .as_ref()
            .map_or(self.tau_factor, |l| l.get().tau_factor);
        if tau_factor >= 1.0 {
            return Ok(None);
        }
        let b = crate::physics::thermo_batch(&self.species, state);
        let mut kap = spyres_next_engine::micro::KapOut::default();
        eval_chunked::<spyres_next_num::Exact, _>(
            &Arc::new(self.kap.clone()),
            spyres_next_engine::micro::BatchKey::new(state.model_number, 7),
            &b,
            &mut kap,
            &mut Vec::new(),
            &mut spyres_next_num::CostCounters::default(),
            DEFAULT_CHUNK,
        )
        .map_err(|e| format!("the photosphere's opacity: {e}"))?;
        Ok(Some(teff_and_l::<spyres_next_num::Exact>(
            state,
            &kap.kap.val,
            (tau_factor, self.tau_base),
        )))
    }

    /// Photospheric radius (cm) of `state` at the `tau_factor` now;
    /// `None` when that is at least 1, where it is the surface face's.
    ///
    /// # Errors
    /// When the opacity of a cell cannot be evaluated.
    pub fn radius_of(
        &self,
        state: &spyres_next_engine::state::State,
    ) -> Result<Option<f64>, String> {
        use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
        let tau_factor = self
            .live
            .as_ref()
            .map_or(self.tau_factor, |l| l.get().tau_factor);
        if tau_factor >= 1.0 {
            return Ok(None);
        }
        let b = crate::physics::thermo_batch(&self.species, state);
        let mut kap = spyres_next_engine::micro::KapOut::default();
        eval_chunked::<spyres_next_num::Exact, _>(
            &Arc::new(self.kap.clone()),
            spyres_next_engine::micro::BatchKey::new(state.model_number, 7),
            &b,
            &mut kap,
            &mut Vec::new(),
            &mut spyres_next_num::CostCounters::default(),
            DEFAULT_CHUNK,
        )
        .map_err(|e| format!("the photosphere's opacity: {e}"))?;
        let r: Vec<f64> = state
            .ln_r
            .iter()
            .map(|v| spyres_next_num::Exact::exp(*v))
            .collect();
        let rmid = crate::rotation_hook::rmid::<spyres_next_num::Exact>(
            &r,
            state.inner.r,
        );
        let m = crate::rotation::enclosed_masses(state);
        Ok(Some(
            photosphere::<spyres_next_num::Exact>(
                &r,
                &m,
                &state.dm,
                &kap.kap.val,
                &rmid,
                (tau_factor, self.tau_base),
                (state.inner.r, state.inner.m),
            )
            .r,
        ))
    }
}

/// MESA's `use_T_tau_gradr_factor` for the convective mixing's own
/// mixing-length theory on the start state: the relation and
/// `tau_factor` of the run's `T_tau` boundary, read from `live` when a
/// hook or relax changes them.
#[derive(Debug, Clone)]
pub struct TTauGradr {
    /// `atm_T_tau_relation`.
    pub relation: TTauRelation,
    /// `tau_factor`.
    pub tau_factor: f64,
    /// MESA's `tau_base` ([`crate::surface::TTau::tau_base`]).
    pub tau_base: f64,
    /// The run's live values ([`crate::irradiation::LiveControls`]).
    pub live: Option<crate::irradiation::LiveControls>,
}

impl TTauGradr {
    /// The relation and `tau_factor` now.
    #[must_use]
    pub fn now(&self) -> (TTauRelation, f64) {
        match &self.live {
            Some(l) => {
                let v = l.get();
                (v.t_tau_relation.unwrap_or(self.relation), v.tau_factor)
            }
            None => (self.relation, self.tau_factor),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{photosphere, Photosphere};
    use spyres_next_num::{Exact, MathPolicy};

    /// Four cells of equal `dtau = 0.25` (unit `rmid`, `dm kap = 4 pi / 4`):
    /// with `tau_surf = 0.1` and `tau_base = 0.6` the photosphere is in
    /// the second cell, 0.25 of the way across in `tau`.
    #[test]
    fn the_photosphere_interpolates_r_cubed_and_m_linearly_in_tau() {
        let r = [4.0, 3.0, 2.0, 1.5];
        let m = [10.0, 9.0, 8.0, 7.0];
        let dm = [1.0; 4];
        let kap = [spyres_const::PI4 / 4.0; 4];
        let rmid = [1.0; 4];
        let p = photosphere::<Exact>(
            &r,
            &m,
            &dm,
            &kap,
            &rmid,
            (0.1 / 0.6, 0.6),
            (1.0, 6.0),
        );
        let tau00 = (0.1 / 0.6) * 0.6 + 0.25;
        let r3 = 27.0 + (8.0 - 27.0) * (0.6 - tau00) / 0.25;
        assert_eq!(p.k, 1);
        assert_eq!(
            p.r.to_bits(),
            Exact::pow(r3, spyres_const::ONE_THIRD).to_bits()
        );
        assert_eq!(p.m.to_bits(), (9.0 - 1.0 * (0.6 - tau00) / 0.25).to_bits());
    }

    #[test]
    fn with_tau_factor_one_the_photosphere_is_the_surface_face() {
        let p = photosphere::<Exact>(
            &[4.0, 3.0],
            &[10.0, 9.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            (1.0, 2.0 / 3.0),
            (1.0, 8.0),
        );
        assert_eq!(
            p,
            Photosphere {
                r: 4.0,
                m: 10.0,
                k: 0
            }
        );
    }
}
