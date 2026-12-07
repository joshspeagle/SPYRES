// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled orbital eccentricity derivatives
//! (`binary/private/binary_edot.f90:33-182`).

use spyres_star::{eval_surf_avg_rotation_info, StarError, StarModel};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::jdot_tides::{
    eval_edot_tidal_hut_q, upstream_tidal_qratio,
};
use crate::physics::mdot::eval_edot_enhancement_isotropic;
use crate::physics::orbit::eval_rlobe;
use crate::system::jdot::star_photosphere_radius_cm;
use crate::system::tides::{eval_star_k_div_t, validate_circ_type};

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
    validate_circ_type(&ctrl.circ_type_1)?;
    validate_circ_type(&ctrl.circ_type_2)?;
    if eccentricity == 0.0 {
        return Ok(EdotBreakdown::default());
    }
    // `#175` (`binary/private/binary_edot.f90:33-99`): upstream `get_edot`
    // omits Peters (1964) gravitational-wave eccentricity decay and sums
    // `edot_tidal + edot_enhance + extra_edot` only (`#160`).
    let edot_tidal = if ctrl.do_tidal_circ {
        let (circ_d, circ_a) = if donor_i == 1 {
            (ctrl.circ_type_1.as_str(), ctrl.circ_type_2.as_str())
        } else {
            (ctrl.circ_type_2.as_str(), ctrl.circ_type_1.as_str())
        };
        let mut et = if circ_d.eq_ignore_ascii_case("None") {
            0.0
        } else {
            let r_d_phot = star_photosphere_radius_cm(donor)?;
            let omega_d = eval_surf_avg_rotation_info(donor).omega;
            // `edot_tidal_Hut` and `k_div_T` form `qratio` from `b% m(b% a_i) /
            // b% m(b% d_i)`, inverted for the accretor
            // (`binary/private/binary_edot.f90:160-168`,
            // `binary/private/binary_tides.f90:406-414`).
            let q_d = upstream_tidal_qratio(m_donor, m_accretor, true);
            let kt_d = eval_star_k_div_t(
                donor,
                m_donor,
                circ_d,
                ctrl.tidal_reduction,
                q_d,
                separation,
                period,
            )?;
            // `#186` (`binary/private/binary_edot.f90:171-172`): `edot_tidal_Hut`
            // multiplies by `b% Ftid_1` unconditionally on both component 1 and
            // component 2 (ignoring `Ftid_2`), reproduced verbatim for MESA `26.4.1`.
            eval_edot_tidal_hut_q(
                kt_d,
                q_d,
                r_d_phot,
                separation,
                eccentricity,
                omega_d,
                period,
                ctrl.ftid_1,
            )
        };
        if let Some(acc) = accretor_star {
            if !circ_a.eq_ignore_ascii_case("None") {
                let r_a_phot = star_photosphere_radius_cm(acc)?;
                let omega_a = eval_surf_avg_rotation_info(acc).omega;
                let q_a = upstream_tidal_qratio(m_donor, m_accretor, false);
                let kt_a = eval_star_k_div_t(
                    acc,
                    m_accretor,
                    circ_a,
                    ctrl.tidal_reduction,
                    q_a,
                    separation,
                    period,
                )?;
                et += eval_edot_tidal_hut_q(
                    kt_a,
                    q_a,
                    r_a_phot,
                    separation,
                    eccentricity,
                    omega_a,
                    period,
                    ctrl.ftid_1,
                );
            }
        }
        if model_twins_flag {
            et += et;
        }
        if et < -ctrl.max_abs_edot_tidal {
            -ctrl.max_abs_edot_tidal
        } else {
            et
        }
    } else {
        0.0
    };
    let edot_enhance = if ctrl.use_eccentricity_enhancement && donor.nz > 0 {
        let rl_d = eval_rlobe(m_donor, m_accretor, separation);
        let r_d_phot = star_photosphere_radius_cm(donor)?;
        let is_kolb = ctrl.mdot_scheme.eq_ignore_ascii_case("Kolb");
        // `binary/private/binary_edot.f90:216` & `binary/private/binary_mdot.f90:843-847`:
        // pass raw surface `rho(1)`, `Peos(1)`, `T(1)`, and `mu(1)` without clamps.
        let mut enh = eval_edot_enhancement_isotropic(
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
        )?;
        if enh > ctrl.max_abs_edot_enhance {
            enh = ctrl.max_abs_edot_enhance;
        }
        enh
    } else {
        0.0
    };
    let extra_edot = 0.0;
    Ok(EdotBreakdown {
        edot_tidal,
        edot_enhance,
        extra_edot,
        edot_total: edot_tidal + edot_enhance + extra_edot,
    })
}
