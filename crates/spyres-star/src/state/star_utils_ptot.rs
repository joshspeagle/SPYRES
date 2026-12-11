// SPDX-License-Identifier: GPL-3.0-or-later
//! `calc_Ptot_ad_tw` (`star/private/star_utils.f90:3371-3438`): the
//! time-weighted total cell pressure, the sum of the EOS, artificial
//! viscosity, `RSP2` turbulent and MLT turbulent pressures in
//! $\mathrm{erg\,cm^{-3}}$, shared by the momentum equation, the Riemann
//! solver and the `PdV` work.

use spyres_const::LN10;

use crate::controls::StarError;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Outputs of `calc_Ptot_ad_tw`.
#[derive(Debug, Clone)]
pub struct PtotTw {
    /// `Ptot_ad` in cell `k`'s own stencil, $\mathrm{erg\,cm^{-3}}$.
    pub ptot: StarAdOrder1,
    /// `d_Ptot_dxa(j)`, one entry per species (zero with `skip_Peos`).
    pub d_ptot_dxa: Vec<f64>,
}

/// `calc_Ptot_ad_tw(s, k, skip_Peos, skip_mlt_Pturb, Ptot_ad, d_Ptot_dxa,
/// ierr)` (`star/private/star_utils.f90:3371-3438`) for 0-based cell `k`.
///
/// The terms are summed in upstream's order
/// `Peos_ad + Pvsc_ad + Ptrb_ad + mlt_Pturb_ad`, each zero when not set
/// (`:3434`), so a signed zero comes out as upstream's. `extra_pressure`
/// (`:3436`), set by the `other_pressure` hook, is added afterwards under
/// `use_other_pressure`.
///
/// # Errors
/// The `ierr` of `calc_Ptrb_ad_tw` (`:3419-3420`), including its
/// `is_bad(Ptrb)` `mesa_error` stop (`:3351-3356`).
pub fn calc_ptot_ad_tw(
    model: &StarModel,
    k: usize,
    skip_peos: bool,
    skip_mlt_pturb: bool,
) -> Result<PtotTw, StarError> {
    let species = model.species;
    // `d_Ptot_dxa = 0d0` (`star_utils.f90:3389`).
    let mut d_ptot_dxa = vec![0.0; species];
    let c = &model.controls;

    let (time_center, alfa, beta) = time_center_weights(model, k);

    // `star_utils.f90:3400-3408`.
    let mut peos_ad = StarAdOrder1::ZERO;
    if !skip_peos {
        peos_ad = crate::hydro::momentum::wrap_peos_00(model, k);
        peos_ad = alfa * peos_ad + beta * model.peos_start[k];
        for (j, d) in d_ptot_dxa.iter_mut().enumerate() {
            *d = model.peos[k]
                * model.aux.dln_peos_dxa_for_partials[k * species + j];
            *d *= alfa;
        }
    }

    // `star_utils.f90:3410-3415`: no time centering for `Pvsc`.
    let mut pvsc_ad = StarAdOrder1::ZERO;
    if c.use_pvsc_art_visc {
        pvsc_ad = crate::hydro::energy::eval_pvsc_cell_ad(model, k);
    }

    // `star_utils.f90:3417-3422`: `Ptrb_ad` is already time weighted.
    let mut ptrb_ad = StarAdOrder1::ZERO;
    if c.rsp2_flag {
        ptrb_ad = crate::rsp::rsp2_ad::eval_rsp2_ptrb_cell_ad(model, k, false)?;
    }

    // `star_utils.f90:3424-3432`.
    let mut mlt_pturb_ad = StarAdOrder1::ZERO;
    if !skip_mlt_pturb && c.mlt_pturb_factor > 0.0 && k > 0 {
        mlt_pturb_ad = mlt_pturb_tw(model, k, time_center, alfa, beta);
    }

    // `star_utils.f90:3434`.
    let mut ptot = peos_ad + pvsc_ad + ptrb_ad + mlt_pturb_ad;

    // `star_utils.f90:3436`.
    if c.use_other_pressure {
        ptot = ptot + model.aux.extra_pressure[k];
    }
    Ok(PtotTw { ptot, d_ptot_dxa })
}

/// `time_center`, `alfa` and `beta` of `calc_Ptot_ad_tw`
/// (`star/private/star_utils.f90:3391-3398`).
fn time_center_weights(model: &StarModel, k: usize) -> (bool, f64, f64) {
    let c = &model.controls;
    let time_center = c.using_velocity_time_centering
        && c.include_p_in_velocity_time_centering
        && model.ln_t[k] / LN10
            <= c.max_logt_for_include_p_and_l_in_velocity_time_centering;
    let alfa = if time_center {
        c.p_theta_for_velocity_time_centering
    } else {
        1.0
    };
    (time_center, alfa, 1.0 - alfa)
}

/// `mlt_Pturb_ad` of `calc_Ptot_ad_tw` at 0-based cell `k > 0`
/// (`star/private/star_utils.f90:3425-3431`):
/// `mlt_Pturb_factor*pow2(mlt_vc_old(k))*get_rho_face(s,k)/3`, blended
/// under time centering with
/// `mlt_Pturb_factor*pow2(mlt_vc_old(k))*(rho_start(k-1) + rho_start(k))/6`.
fn mlt_pturb_tw(
    model: &StarModel,
    k: usize,
    time_center: bool,
    alfa: f64,
    beta: f64,
) -> StarAdOrder1 {
    let c = &model.controls;
    let vc_old = model.aux.mlt_vc_old[k];
    let mut mlt_pturb_ad = c.mlt_pturb_factor
        * spyres_math::pow2(vc_old)
        * crate::state::star_utils_face::get_rho_face(model, k)
        / 3.0;
    if time_center {
        let mlt_pturb_start = c.mlt_pturb_factor
            * spyres_math::pow2(vc_old)
            * (model.aux.rho_start[k - 1] + model.aux.rho_start[k])
            / 6.0;
        mlt_pturb_ad = alfa * mlt_pturb_ad + beta * mlt_pturb_start;
    }
    mlt_pturb_ad
}

/// The `mlt_Pturb_ad` term alone of `calc_Ptot_ad_tw` at 0-based cell
/// `k > 0` (`star/private/star_utils.f90:3424-3432`), for callers and tests
/// that inspect it separately.
#[must_use]
pub fn calc_mlt_pturb_ad_tw(model: &StarModel, k: usize) -> StarAdOrder1 {
    let (time_center, alfa, beta) = time_center_weights(model, k);
    mlt_pturb_tw(model, k, time_center, alfa, beta)
}
