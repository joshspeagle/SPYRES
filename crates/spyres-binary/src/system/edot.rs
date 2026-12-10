// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled orbital eccentricity derivatives
//! (`binary/private/binary_edot.f90:33-182`).

use spyres_star::{eval_surf_avg_rotation_info, StarError, StarModel};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::jdot_tides::{
    eval_edot_tidal_hut_q, upstream_tidal_qratio,
};
use crate::physics::mdot::eval_edot_enhancement_isotropic;
use crate::physics::mdot_implicit::fortran_str_eq;
use crate::physics::orbit::eval_rlobe;
use crate::step::extras::BinaryExtras;
use crate::system::jdot::star_photosphere_radius_cm;
use crate::system::system::{BinaryCompanion, BinarySystem};
use crate::system::tides::eval_star_k_div_t;

/// Eccentricity-rate terms applied by the orbital update ($\mathrm{s}^{-1}$).
///
/// These are the values the engine used, stored so that `binary_history.data`
/// reports them (`b% edot`, `b% edot_tidal`, `b% edot_enhance` in
/// `binary/private/binary_history.f90`) and never a recomputed quantity.
/// Upstream `get_edot` (`binary/private/binary_edot.f90:93`) sums only
/// `edot_tidal + edot_enhance + extra_edot` (`#175`, `#160`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct EdotBreakdown {
    /// Tidal circularisation term (`edot_tidal`).
    pub edot_tidal: f64,
    /// Eccentricity-enhancement term (`edot_enhance`).
    pub edot_enhance: f64,
    /// User-defined extra eccentricity rate (`extra_edot`).
    pub extra_edot: f64,
    /// Sum applied to the eccentricity (`edot = edot_tidal + edot_enhance + extra_edot`).
    pub edot_total: f64,
}

/// Evaluates gated orbital eccentricity derivative $\dot{e}$ ($\mathrm{s}^{-1}$)
/// (`get_edot` in `binary/private/binary_edot.f90:33-182`).
#[allow(clippy::too_many_arguments)]
pub fn eval_coupled_edot(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
) -> Result<f64, StarError> {
    Ok(eval_coupled_edot_breakdown(
        ctrl,
        donor,
        accretor_star,
        donor_i,
        m_donor,
        m_accretor,
        separation,
        period,
        eccentricity,
    )?
    .edot_total)
}

/// Evaluates the terms of the gated orbital eccentricity derivative
/// (`get_edot` in `binary/private/binary_edot.f90:33-182`).
#[allow(clippy::too_many_arguments)]
pub fn eval_coupled_edot_breakdown(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
) -> Result<EdotBreakdown, StarError> {
    eval_coupled_edot_breakdown_with_twins(
        ctrl,
        donor,
        accretor_star,
        donor_i,
        m_donor,
        m_accretor,
        separation,
        period,
        eccentricity,
        false,
    )
}

/// Evaluates `get_edot` (`binary/private/binary_edot.f90:33-182`) with
/// `model_twins_flag` doubling `edot_tidal` (`binary/private/binary_edot.f90:141-143`).
#[allow(clippy::too_many_arguments)]
pub fn eval_coupled_edot_breakdown_with_twins(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    model_twins_flag: bool,
) -> Result<EdotBreakdown, StarError> {
    if eccentricity == 0.0 {
        return Ok(EdotBreakdown::default());
    }
    let edot_tidal = if ctrl.do_tidal_circ {
        eval_edot_tidal_default(
            ctrl,
            donor,
            accretor_star,
            donor_i,
            m_donor,
            m_accretor,
            separation,
            period,
            eccentricity,
            model_twins_flag,
        )?
    } else {
        0.0
    };
    let edot_enhance = if ctrl.use_eccentricity_enhancement {
        eval_edot_enhance_default(
            ctrl,
            donor,
            m_donor,
            m_accretor,
            separation,
            eccentricity,
        )?
    } else {
        0.0
    };
    Ok(combine_edot(ctrl, edot_tidal, edot_enhance, 0.0))
}

/// Applies the `max_abs_edot_tidal` and `max_abs_edot_enhance` limits and
/// sums the terms (`binary/private/binary_edot.f90:58-60, 77-79, 93`).
fn combine_edot(
    ctrl: &BinaryInlistControls,
    mut edot_tidal: f64,
    mut edot_enhance: f64,
    extra_edot: f64,
) -> EdotBreakdown {
    if edot_tidal < -ctrl.max_abs_edot_tidal {
        edot_tidal = -ctrl.max_abs_edot_tidal;
    }
    if edot_enhance > ctrl.max_abs_edot_enhance {
        edot_enhance = ctrl.max_abs_edot_enhance;
    }
    EdotBreakdown {
        edot_tidal,
        edot_enhance,
        extra_edot,
        edot_total: edot_tidal + edot_enhance + extra_edot,
    }
}

/// `edot_tidal_Hut` contribution of one star for its `circ_type`
/// (`binary/private/binary_edot.f90:117-137`): `"Hut_conv"` and `"Hut_rad"`
/// (case-sensitive); any other value adds nothing after a warning.
#[allow(clippy::too_many_arguments)]
fn edot_tidal_one_star(
    ctrl: &BinaryInlistControls,
    star: &StarModel,
    circ_type: &str,
    circ_name: &str,
    is_donor: bool,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
) -> Result<Option<f64>, StarError> {
    let prescription = if fortran_str_eq(circ_type, "Hut_conv") {
        "Hut_conv"
    } else if fortran_str_eq(circ_type, "Hut_rad") {
        "Hut_rad"
    } else {
        println!(" Unrecognized {circ_name} {circ_type}");
        return Ok(None);
    };
    let r_phot = star_photosphere_radius_cm(star)?;
    let omega = eval_surf_avg_rotation_info(star).omega;
    // `edot_tidal_Hut` and `k_div_T` form `qratio` from `b% m(b% a_i) /
    // b% m(b% d_i)`, inverted for the accretor
    // (`binary/private/binary_edot.f90:160-168`,
    // `binary/private/binary_tides.f90:406-414`).
    let q = upstream_tidal_qratio(m_donor, m_accretor, is_donor);
    let m_star = if is_donor { m_donor } else { m_accretor };
    let kt = eval_star_k_div_t(
        star,
        m_star,
        prescription,
        ctrl.tidal_reduction,
        q,
        separation,
        period,
    )?;
    // `#186` (`binary/private/binary_edot.f90:171-172`): `edot_tidal_Hut`
    // multiplies by `b% Ftid_1` for both components, reproduced verbatim.
    Ok(Some(eval_edot_tidal_hut_q(
        kt,
        q,
        r_phot,
        separation,
        eccentricity,
        omega,
        period,
        ctrl.ftid_1,
    )))
}

/// `edot_tidal` (`binary/private/binary_edot.f90:103-144`): star 1 then
/// star 2, skipping a point mass, doubled for twins.
///
/// # Errors
/// Propagates photosphere and `k_div_T` errors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_edot_tidal_default(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    accretor_star: Option<&StarModel>,
    donor_i: usize,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    model_twins_flag: bool,
) -> Result<f64, StarError> {
    let mut edot_tidal = 0.0;
    for star_i in 1..=2_usize {
        let (star, is_donor) = if star_i == donor_i {
            (Some(donor), true)
        } else {
            (accretor_star, false)
        };
        let Some(star) = star else {
            continue;
        };
        let (circ_type, circ_name) = if star_i == 1 {
            (ctrl.circ_type_1.as_str(), "circ_type_1")
        } else {
            (ctrl.circ_type_2.as_str(), "circ_type_2")
        };
        if let Some(v) = edot_tidal_one_star(
            ctrl,
            star,
            circ_type,
            circ_name,
            is_donor,
            m_donor,
            m_accretor,
            separation,
            period,
            eccentricity,
        )? {
            edot_tidal = if star_i == 1 { v } else { edot_tidal + v };
        }
    }
    if model_twins_flag {
        edot_tidal += edot_tidal;
    }
    Ok(edot_tidal)
}

/// `edot_enhancement_Isotropic` on the donor
/// (`binary/private/binary_mdot.f90:822-878` via
/// `binary/private/binary_edot.f90:186-230`).
///
/// # Errors
/// Propagates photosphere and integration errors.
pub(crate) fn eval_edot_enhance_default(
    ctrl: &BinaryInlistControls,
    donor: &StarModel,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    eccentricity: f64,
) -> Result<f64, StarError> {
    let rl_d = eval_rlobe(m_donor, m_accretor, separation);
    let r_d_phot = star_photosphere_radius_cm(donor)?;
    let is_kolb = fortran_str_eq(&ctrl.mdot_scheme, "Kolb");
    // `binary/private/binary_edot.f90:216` & `binary/private/binary_mdot.f90:843-847`:
    // pass raw surface `rho(1)`, `Peos(1)`, `T(1)`, and `mu(1)` without clamps.
    eval_edot_enhancement_isotropic(
        m_donor,
        m_accretor,
        r_d_phot,
        rl_d,
        eccentricity,
        donor.rho[0],
        donor.peos[0],
        donor.t[0],
        donor.mu[0],
        &donor.r,
        &donor.peos,
        &donor.t,
        &donor.mu,
        &donor.gamma1,
        is_kolb,
        ctrl.anomaly_steps,
    )
}

impl BinarySystem {
    /// `get_edot` (`binary/private/binary_edot.f90:32-98`) for the
    /// orbital update of `binary_evolve_step`, with the `use_other_edot_tidal`,
    /// `use_other_edot_enhance` and `use_other_extra_edot` hooks.
    ///
    /// # Errors
    /// Propagates default-term and hook errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_edot_for_step(
        &mut self,
        extras: &mut dyn BinaryExtras,
        m_donor: f64,
        m_accretor: f64,
        separation: f64,
        period: f64,
        eccentricity: f64,
    ) -> Result<EdotBreakdown, StarError> {
        if eccentricity == 0.0 {
            return Ok(EdotBreakdown::default());
        }
        let edot_tidal = if !self.controls.do_tidal_circ {
            0.0
        } else if self.controls.use_other_edot_tidal {
            extras.other_edot_tidal(self)?
        } else {
            let acc = match &self.companion {
                BinaryCompanion::PointMass { .. } => None,
                BinaryCompanion::Star(s2) => Some(&**s2),
            };
            eval_edot_tidal_default(
                &self.controls,
                &self.donor,
                acc,
                self.donor_i,
                m_donor,
                m_accretor,
                separation,
                period,
                eccentricity,
                self.model_twins_flag,
            )?
        };
        let edot_enhance = if !self.controls.use_eccentricity_enhancement {
            0.0
        } else if self.controls.use_other_edot_enhance {
            extras.other_edot_enhance(self)?
        } else {
            eval_edot_enhance_default(
                &self.controls,
                &self.donor,
                m_donor,
                m_accretor,
                separation,
                eccentricity,
            )?
        };
        let extra_edot = if self.controls.use_other_extra_edot {
            extras.other_extra_edot(self)?
        } else {
            0.0
        };
        Ok(combine_edot(
            &self.controls,
            edot_tidal,
            edot_enhance,
            extra_edot,
        ))
    }
}
