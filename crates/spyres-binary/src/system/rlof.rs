// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled RLOF/wind/Eddington mass-transfer accounting and accretion
//! composition transfer (`binary/private/binary_mdot.f90:428-1021`).

use spyres_const::{MSUN, RSUN, SECYER, STANDARD_CGRAV};
use spyres_star::{
    cached_photosphere_info, surface_avg_x_by_name, StarError, StarModel,
};

use crate::inlist::controls::{
    ensure_no_unported_binary_driver_controls, BinaryInlistControls,
};
use crate::physics::edd_wind::{
    eval_accreted_material_j, eval_bondi_hoyle_wind_fraction,
    eval_point_mass_edd_and_retention,
};
use crate::physics::mdot::{
    eval_arras_mdot_thin, eval_arras_mdot_thin_with_period,
    eval_kolb_mdot_eccentric_photosphere, eval_kolb_mdot_thick_photosphere,
    eval_ritter_mdot_eccentric,
};
use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
use crate::system::jdot::star_photosphere_radius_cm;
use crate::system::wind::eval_star_intrinsic_wind_cgs_eccentric_with_b_r;

/// Per-step wind, RLOF, Eddington, and system mass-loss accounting (`adjust_mdots`
/// in `binary/private/binary_mdot.f90:506-660`, indexed `[donor_slot, accretor_slot]`).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct CoupledMdotAccounting {
    /// Intrinsic stellar wind rates `[mdot_wind_donor, mdot_wind_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_wind_intrinsic: [f64; 2],
    /// Bondi-Hoyle wind transfer fractions `[f_wind_donor, f_wind_accretor]`.
    pub wind_xfer_fraction: [f64; 2],
    /// Transferred wind rates `[mdot_wind_tr_donor, mdot_wind_tr_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_wind_transfer: [f64; 2],
    /// Escaping wind rates `[mdot_sys_wind_donor, mdot_sys_wind_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_wind: [f64; 2],
    /// Isotropic RLOF/Eddington/radiation ejection `[mdot_sys_tr_donor, mdot_sys_tr_accretor]` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_transfer: [f64; 2],
    /// Circumbinary coplanar toroid mass-loss rate `mdot_system_cct` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub mdot_system_cct: f64,
    /// Fixed mass-transfer fraction `1 - alpha - beta - delta` stored by `adjust_mdots`
    /// (`binary/private/binary_mdot.f90:513-514`).
    pub fixed_xfer_fraction: f64,
    /// Net stellar/point-mass rates `[mstar_dot_donor, mstar_dot_accretor]` ($\mathrm{g\,s^{-1}}$).
    pub component_mdot: [f64; 2],
    /// Retained RLOF + wind accretion rate on companion ($\ge 0$, $\mathrm{g\,s^{-1}}$).
    pub retained_accretion_rate: f64,
    /// Specific angular momentum of accreted material $j_{\mathrm{acc}}$ ($\mathrm{cm^2\,s^{-1}}$).
    pub accreted_material_j: f64,
    /// Accretion stream mode (`b% accretion_mode`: `0`, `1` ballistic, `2` Keplerian disk).
    #[serde(default)]
    pub accretion_mode: i64,
    /// Ratio `b% acc_am_div_kep_am = accreted_material_j / j_kep` (`binary/private/binary_mdot.f90:980-981`).
    #[serde(default)]
    pub acc_am_div_kep_am: f64,
    /// Point-mass Eddington accretion limit $\dot{M}_{\mathrm{Edd}}$ ($\mathrm{g\,s^{-1}}$).
    pub mdot_edd: f64,
    /// Point-mass radiative efficiency $\eta$.
    pub mdot_edd_eta: f64,
    /// Point-mass accretion luminosity $L_{\mathrm{acc}}$ ($\mathrm{erg\,s^{-1}}$).
    pub accretion_luminosity: f64,
    /// Arriving transfer rate at accretor `actual_mtransfer_rate` ($\le 0$, $\mathrm{g\,s^{-1}}$).
    pub actual_mtransfer_rate: f64,
}

/// Maximum accretion species array length (`max_num_accretion_species`,
/// `star_data/public/star_data_def.inc:365`).
pub const MAX_NUM_ACCRETION_SPECIES: usize = 250;

/// Copies mass-weighted removed composition `xa_removed` from the mass-losing
/// star into the accreting star's `accretion_species_*` controls
/// (`set_accretion_composition` in `binary/private/binary_mdot.f90:988-1021`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the mass-losing star's `species`
/// exceeds [`MAX_NUM_ACCRETION_SPECIES`] or its `iso_names` slice is shorter
/// than `species`.
pub fn set_accretion_composition(
    donor: &mut StarModel,
    accretor: &mut StarModel,
    acc_is_accretor: bool,
) -> Result<(), StarError> {
    let (src, dst, role) = if acc_is_accretor {
        (&*donor, accretor, "accretor")
    } else {
        (&*accretor, donor, "donor")
    };
    if src.species > MAX_NUM_ACCRETION_SPECIES {
        return Err(StarError::InvalidInput(format!(
            "set_accretion_composition: nuclear network is too large for \
             {role} ({} > max_num_accretion_species = \
             {MAX_NUM_ACCRETION_SPECIES}, binary_mdot.f90:999-1013)",
            src.species
        )));
    }
    if src.iso_names.len() < src.species {
        return Err(StarError::InvalidInput(format!(
            "set_accretion_composition: source star iso_names length {} < \
             species {}",
            src.iso_names.len(),
            src.species
        )));
    }
    if src.aux.xa_removed.len() < src.species {
        return Err(StarError::InvalidInput(format!(
            "set_accretion_composition: source star xa_removed length {} < \
             species {}",
            src.aux.xa_removed.len(),
            src.species
        )));
    }
    dst.controls.accrete_same_as_surface = false;
    dst.controls.accrete_given_mass_fractions = true;
    dst.controls.mix_wind.num_accretion_species = src.species;
    dst.controls.accretion_species_id = src.iso_names[..src.species].to_vec();
    dst.controls.accretion_species_xa =
        src.aux.xa_removed[..src.species].to_vec();
    Ok(())
}

/// Evaluates coupled winds, Bondi-Hoyle wind transfer, and Eddington retention
/// (`binary_mdot.f90:428-622`) using [`DefaultBinaryExtras`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_coupled_mdots(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
) -> Result<CoupledMdotAccounting, StarError> {
    prepare_coupled_mdots_with_extras(
        ctrl,
        donor,
        accretor_star,
        point_mass_state,
        donor_i,
        rl,
        separation,
        eccentricity,
        trial_mtransfer_rate,
        ignore_rlof,
        &mut DefaultBinaryExtras,
    )
}

/// Evaluates coupled winds, Bondi-Hoyle wind transfer, decoupled Eddington
/// retention vs. radiation-corrected accretion (`binary_mdot.f90:428-622`), and
/// configures `donor` and optional `accretor` `mstar_dot` and
/// `accreted_material_j` before `star_evolve_step_part2`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_coupled_mdots_with_extras(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<CoupledMdotAccounting, StarError> {
    prepare_coupled_mdots_for_trial(
        ctrl,
        donor,
        accretor_star,
        point_mass_state,
        donor_i,
        rl,
        None,
        separation,
        eccentricity,
        trial_mtransfer_rate,
        ignore_rlof,
        extras,
        false,
    )
}

/// Evaluates `adjust_mdots` (`binary/private/binary_mdot.f90:495-622`),
/// optionally skipping accretor wind and accretion updates during implicit
/// redos when `s_accretor` hit `was_in_implicit_wind_limit` (`:526, 555`).
/// When `star_b_r_cm` (`[b% r(1), b% r(2)]`) is supplied by [`BinarySystem`],
/// Tout wind enhancement, Bondi-Hoyle wind transfer, and accreted angular
/// momentum read stored `b% r` (`binary_wind.f90:118,155`,
/// `binary_mdot.f90:970-981`, `binary_evolve.f90:606-607`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_coupled_mdots_for_trial(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    mut accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    star_b_r_cm: Option<[f64; 2]>,
    separation: f64,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
    skip_accretor_implicit_wind: bool,
) -> Result<CoupledMdotAccounting, StarError> {
    ensure_no_unported_binary_driver_controls(ctrl, false)?;
    let mtransfer_rate = if ignore_rlof {
        0.0
    } else {
        trial_mtransfer_rate
    };
    let (
        enh_d,
        b_d,
        do_wt_d,
        abh_d,
        bbh_d,
        maxf_d,
        enh_a,
        b_a,
        do_wt_a,
        abh_a,
        bbh_a,
        maxf_a,
    ) = if donor_i == 1 {
        (
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
            ctrl.do_wind_mass_transfer_1,
            ctrl.wind_bh_alpha_1,
            ctrl.wind_bh_beta_1,
            ctrl.max_wind_transfer_fraction_1,
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
            ctrl.do_wind_mass_transfer_2,
            ctrl.wind_bh_alpha_2,
            ctrl.wind_bh_beta_2,
            ctrl.max_wind_transfer_fraction_2,
        )
    } else {
        (
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
            ctrl.do_wind_mass_transfer_2,
            ctrl.wind_bh_alpha_2,
            ctrl.wind_bh_beta_2,
            ctrl.max_wind_transfer_fraction_2,
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
            ctrl.do_wind_mass_transfer_1,
            ctrl.wind_bh_alpha_1,
            ctrl.wind_bh_beta_1,
            ctrl.max_wind_transfer_fraction_1,
        )
    };

    let m_d = donor.mstar;
    let m_a = point_mass_state
        .map(|(m, _)| m)
        .or_else(|| accretor_star.as_deref().map(|s| s.mstar))
        .unwrap_or(0.0);

    let acc_i = 3 - donor_i;
    let d_slot = donor_i.saturating_sub(1).min(1);
    let a_slot = 1 - d_slot;
    let r_d_phot = match star_b_r_cm {
        Some(b_r) => b_r[d_slot],
        None => star_photosphere_radius_cm(donor)?,
    };
    let r_a_phot_opt = star_b_r_cm.map(|b_r| b_r[a_slot]);
    let w_d = eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
        donor,
        donor_i,
        rl[0],
        Some(r_d_phot),
        enh_d,
        b_d,
        eccentricity,
        ctrl.anomaly_steps,
        ignore_rlof,
        extras,
    )?;
    let w_a = match accretor_star.as_deref_mut() {
        Some(acc) if skip_accretor_implicit_wind => acc.mstar_dot,
        Some(acc) => eval_star_intrinsic_wind_cgs_eccentric_with_b_r(
            acc,
            acc_i,
            rl[1],
            r_a_phot_opt,
            enh_a,
            b_a,
            eccentricity,
            ctrl.anomaly_steps,
            ignore_rlof,
            extras,
        )?,
        None => 0.0,
    };

    let f_wt_d = if do_wt_d {
        eval_bondi_hoyle_wind_fraction(
            m_d,
            m_a,
            r_d_phot,
            separation,
            eccentricity,
            abh_d,
            bbh_d,
            maxf_d,
        )
    } else {
        0.0
    };
    let f_wt_a = match accretor_star.as_deref() {
        Some(acc) if do_wt_a => {
            let r_a_phot = match r_a_phot_opt {
                Some(r) => r,
                None => star_photosphere_radius_cm(acc)?,
            };
            eval_bondi_hoyle_wind_fraction(
                m_a,
                m_d,
                r_a_phot,
                separation,
                eccentricity,
                abh_a,
                bbh_a,
                maxf_a,
            )
        }
        _ => 0.0,
    };

    let w_tr_d = w_d * f_wt_d;
    let w_tr_a = w_a * f_wt_a;
    let donor_net_mdot = mtransfer_rate + w_d - w_tr_a;
    // `binary/private/binary_mdot.f90:548-550` and
    // `star/private/evolve_support.f90:100`: upstream sets `s_donor% mstar_dot`
    // directly without mutating `mass_change` or `use_other_adjust_mdot` (so
    // `part1` snapshots `mstar_dot_old` per step).
    donor.controls.mix_wind.use_accreted_material_j = false;
    donor.mstar_dot = donor_net_mdot;

    let fixed_xfer = 1.0
        - ctrl.mass_transfer_alpha
        - ctrl.mass_transfer_beta
        - ctrl.mass_transfer_delta;
    let mut out = CoupledMdotAccounting {
        mdot_wind_intrinsic: [w_d, w_a],
        wind_xfer_fraction: [f_wt_d, f_wt_a],
        mdot_wind_transfer: [w_tr_d, w_tr_a],
        mdot_system_wind: [w_d - w_tr_d, w_a - w_tr_a],
        fixed_xfer_fraction: fixed_xfer,
        ..CoupledMdotAccounting::default()
    };

    if let Some((m_pm, m_bh_eq)) = point_mass_state {
        apply_point_mass_retention(
            &mut out,
            donor,
            ctrl,
            m_pm,
            m_bh_eq,
            mtransfer_rate,
            w_tr_d,
            donor_net_mdot,
        )?;
    } else if let Some(acc) = accretor_star {
        // `binary/private/binary_mdot.f90:513-514`: unclamped `1 - alpha -
        // beta - delta`.
        let actual_tr = mtransfer_rate * fixed_xfer + w_tr_d;
        let retained = -actual_tr;
        out.actual_mtransfer_rate = actual_tr;
        out.retained_accretion_rate = retained;
        if skip_accretor_implicit_wind {
            // `binary/private/binary_mdot.f90:555`: keep accretor `mstar_dot`
            // and `accreted_material_j` untouched when skipping accretor.
            out.accreted_material_j = acc.controls.mix_wind.accreted_material_j;
            out.component_mdot = [donor_net_mdot, acc.mstar_dot];
        } else {
            let acc_net_mdot = retained + w_a;
            // `binary/private/binary_mdot.f90:552-560`: upstream updates
            // `s_accretor% mstar_dot` directly without touching `mass_change`.
            acc.mstar_dot = acc_net_mdot;
            let (j_acc, acc_mode, acc_ratio) = if ctrl.do_j_accretion {
                let r_a_phot = match r_a_phot_opt {
                    Some(r) => r,
                    None => star_photosphere_radius_cm(acc)?,
                };
                let (j_acc, mode) =
                    eval_accreted_material_j(m_d, m_a, r_a_phot, separation);
                let j_kep = (STANDARD_CGRAV * m_a * r_a_phot).sqrt();
                (j_acc, i64::from(mode), j_acc / j_kep)
            } else {
                (0.0, 0_i64, 0.0)
            };
            out.accreted_material_j = j_acc;
            out.accretion_mode = acc_mode;
            out.acc_am_div_kep_am = acc_ratio;
            // `run_binary_support.f90:261-263` & `binary_mdot.f90:562-572`:
            // apply `do_j_accretion` unconditionally across net `mstar_dot`.
            acc.controls.mix_wind.use_accreted_material_j = ctrl.do_j_accretion;
            acc.controls.mix_wind.accreted_material_j = out.accreted_material_j;
            out.component_mdot = [donor_net_mdot, acc_net_mdot];
        }
        // `binary/private/binary_mdot.f90:605-614`: only ascribe `alpha`/`beta`/`delta`
        // outflows when net RLOF + donor wind transfer leaves the donor (`< 0`).
        if mtransfer_rate + w_tr_d < 0.0 {
            out.mdot_system_transfer = [
                mtransfer_rate * ctrl.mass_transfer_alpha,
                mtransfer_rate * ctrl.mass_transfer_beta,
            ];
            out.mdot_system_cct = mtransfer_rate * ctrl.mass_transfer_delta;
        }
    }
    Ok(out)
}

/// Evaluates the explicit mass-transfer prescription (`"Ritter"`, `"Kolb"`, or `"Arras"`)
/// on the post-step donor profile (`get_info_for_explicit_mdot` in `binary_mdot.f90:662-683`)
/// using upstream's default `anomaly_steps = 500`.
pub fn eval_scheme_explicit_mdot(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    eccentricity: f64,
) -> Result<f64, StarError> {
    eval_scheme_explicit_mdot_with_steps(
        scheme,
        donor,
        m_accretor,
        rl_donor,
        separation,
        eccentricity,
        500,
    )
}

/// Evaluates the explicit mass-transfer prescription (`"Ritter"`, `"Kolb"`, or `"Arras"`)
/// on the post-step donor profile (`get_info_for_explicit_mdot` in `binary_mdot.f90:662-683`),
/// integrating eccentric orbits over `anomaly_steps` (`binary_mdot.f90:850,918`)
/// and using photospheric radius `b% r(d_i)` (`binary_mdot.f90:845,870,913`).
pub fn eval_scheme_explicit_mdot_with_steps(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    eccentricity: f64,
    anomaly_steps: usize,
) -> Result<f64, StarError> {
    eval_scheme_explicit_mdot_inner(
        scheme,
        donor,
        m_accretor,
        rl_donor,
        separation,
        None,
        eccentricity,
        anomaly_steps,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn eval_scheme_explicit_mdot_with_period(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    period_sec: f64,
    eccentricity: f64,
    anomaly_steps: usize,
) -> Result<f64, StarError> {
    eval_scheme_explicit_mdot_inner(
        scheme,
        donor,
        m_accretor,
        rl_donor,
        separation,
        Some(period_sec),
        eccentricity,
        anomaly_steps,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_scheme_explicit_mdot_inner(
    scheme: &str,
    donor: &StarModel,
    m_accretor: f64,
    rl_donor: f64,
    separation: f64,
    period_sec: Option<f64>,
    eccentricity: f64,
    anomaly_steps: usize,
) -> Result<f64, StarError> {
    if donor.nz == 0 {
        return Ok(0.0);
    }
    // `binary/private/binary_mdot.f90:695,715,775,802,845,870,913` reads
    // cached `b% r(b% d_i) = Rsun * s_donor% photosphere_r`.
    let (m_d, r_d) =
        (donor.mstar, RSUN * cached_photosphere_info(donor)?.r_rsun);
    // `binary/private/binary_mdot.f90:693-697, 800-804, 843-847`: upstream
    // reads raw zone-1 `rho`, `Peos`, `T`, and `mu` without synthetic floors.
    let (rho0, p0, t0, mu0) =
        (donor.rho[0], donor.peos[0], donor.t[0], donor.mu[0]);
    let mdot = if scheme.eq_ignore_ascii_case("Arras") {
        match period_sec {
            Some(p) => eval_arras_mdot_thin_with_period(
                m_d, m_accretor, separation, p, r_d, rho0, t0, mu0,
            ),
            None => eval_arras_mdot_thin(
                m_d, m_accretor, separation, r_d, rho0, t0, mu0,
            ),
        }
    } else if scheme.eq_ignore_ascii_case("Kolb") {
        let thin = eval_ritter_mdot_eccentric(
            m_d,
            m_accretor,
            r_d,
            rl_donor,
            eccentricity,
            rho0,
            p0,
            t0,
            mu0,
            true,
            anomaly_steps,
        );
        // `binary/private/binary_mdot.f90:775, 913`: upstream gates the
        // optically thick Kolb integral on photospheric `b% r(b% d_i)`.
        let thick = if eccentricity > 0.0 {
            eval_kolb_mdot_eccentric_photosphere(
                m_d,
                m_accretor,
                r_d,
                rl_donor,
                eccentricity,
                &donor.r,
                &donor.peos,
                &donor.t,
                &donor.mu,
                &donor.gamma1,
                anomaly_steps,
            )?
        } else {
            eval_kolb_mdot_thick_photosphere(
                m_d,
                m_accretor,
                r_d,
                rl_donor,
                &donor.r,
                &donor.peos,
                &donor.t,
                &donor.mu,
                &donor.gamma1,
            )?
        };
        thin + thick
    } else if scheme.eq_ignore_ascii_case("Ritter") {
        eval_ritter_mdot_eccentric(
            m_d,
            m_accretor,
            r_d,
            rl_donor,
            eccentricity,
            rho0,
            p0,
            t0,
            mu0,
            false,
            anomaly_steps,
        )
    } else {
        return Err(StarError::InvalidInput(format!(
            "unsupported explicit mdot_scheme '{scheme}' (expected 'Ritter', 'Kolb', or 'Arras')"
        )));
    };
    Ok(mdot)
}

/// Blends explicit mass-transfer rate with the previous step's rate (`cur_mdot_frac`),
/// clamping positive explicit rates to zero before blending (`binary_evolve.f90:439-447`),
/// and caps at `max_explicit_abs_mdot` ($M_\odot\,\mathrm{yr}^{-1}$).
#[must_use]
pub fn blend_explicit_mdot(
    prev_mdot: f64,
    explicit_mdot: f64,
    cur_mdot_frac: f64,
    max_explicit_abs_mdot_msun_yr: f64,
) -> f64 {
    // `binary/private/binary_evolve.f90:439-446`.
    let clamped_explicit = if explicit_mdot > 0.0 {
        0.0
    } else {
        explicit_mdot
    };
    let blended =
        prev_mdot * cur_mdot_frac + (1.0 - cur_mdot_frac) * clamped_explicit;
    if -blended / (MSUN / SECYER) > max_explicit_abs_mdot_msun_yr {
        -max_explicit_abs_mdot_msun_yr * MSUN / SECYER
    } else {
        blended
    }
}

/// Returns whether stellar hard timestep limits are suppressed on `star`
/// (`star/private/timestep.f90` `skip_hard_limit`: `timestep_hold >= model_number`
/// or `relax_hard_limits_after_retry` on a retried model, unless
/// `never_skip_hard_limits` is `true`).
#[must_use]
pub fn star_skips_hard_limits(star: &StarModel) -> bool {
    let ts = &star.controls.ts_stop;
    if ts.never_skip_hard_limits {
        return false;
    }
    let sh = &star.aux.step_hist;
    i64::try_from(star.model_number).is_ok_and(|n| sh.timestep_hold >= n)
        || (ts.relax_hard_limits_after_retry
            && i64::try_from(star.model_number)
                == Ok(sh.model_number_for_last_retry))
}

/// Updates Eddington-limited point-mass accretion accounting fields on `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_point_mass_retention(
    out: &mut CoupledMdotAccounting,
    donor: &StarModel,
    ctrl: &BinaryInlistControls,
    m_pm: f64,
    m_bh_eq: f64,
    mtransfer_rate: f64,
    w_tr_d: f64,
    donor_net_mdot: f64,
) -> Result<(), StarError> {
    // `binary/private/binary_mdot.f90:473` reads `b% s_donor% surface_h1`,
    // computed in `do_report` via `surface_avg_x(s, h1)` over
    // `surface_avg_abundance_dq` (`star/private/evolve.f90:409, 1774`,
    // `star/private/report.f90:260`), and `:470` reads `s_donor% opacity(1)`.
    if donor.nz == 0 || donor.species == 0 {
        return Err(StarError::InvalidInput(String::from(
            "apply_point_mass_retention requires donor nz > 0 and species > 0 for surface_h1 (binary/private/binary_mdot.f90:473)",
        )));
    }
    let x_surf = surface_avg_x_by_name(donor, "h1");
    let Some(&kap_surf) = donor.opacity.first() else {
        return Err(StarError::InvalidInput(String::from(
            "apply_point_mass_retention requires non-empty donor opacity(1) (binary/private/binary_mdot.f90:470)",
        )));
    };
    let pm = eval_point_mass_edd_and_retention(
        m_pm,
        m_bh_eq,
        x_surf,
        kap_surf,
        ctrl.use_es_opacity_for_mdot_edd,
        ctrl.use_this_for_mdot_edd_eta,
        ctrl.use_this_for_mdot_edd,
        ctrl.limit_retention_by_mdot_edd,
        ctrl.use_radiation_corrected_transfer_rate,
        mtransfer_rate,
        w_tr_d,
        ctrl.mass_transfer_alpha,
        ctrl.mass_transfer_beta,
        ctrl.mass_transfer_delta,
    );
    out.mdot_edd = pm.mdot_edd;
    out.mdot_edd_eta = pm.mdot_edd_eta;
    out.accretion_luminosity = pm.accretion_luminosity;
    out.actual_mtransfer_rate = pm.actual_mtransfer_rate;
    out.retained_accretion_rate = pm.component_mdot_accretor;
    out.component_mdot = [donor_net_mdot, pm.component_mdot_accretor];
    out.mdot_system_transfer = [
        pm.mdot_system_transfer_donor,
        pm.mdot_system_transfer_accretor,
    ];
    out.mdot_system_cct = pm.mdot_system_cct;
    Ok(())
}
