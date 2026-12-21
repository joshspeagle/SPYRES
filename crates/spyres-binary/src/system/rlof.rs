// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled RLOF/wind/Eddington mass-transfer accounting and accretion
//! composition transfer (`binary/private/binary_mdot.f90:428-1021`).

use spyres_const::{MSUN, RSUN, SECYER, STANDARD_CGRAV};
use spyres_star::{
    cached_photosphere_info, surface_avg_x_by_name, StarError, StarModel,
};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::edd_wind::{
    eval_accreted_material_j, eval_bondi_hoyle_wind_fraction,
    eval_point_mass_edd_and_retention, eval_point_mass_retention_with_edd,
};
use crate::physics::mdot::{
    eval_arras_mdot_thin, eval_arras_mdot_thin_with_period,
    eval_kolb_mdot_eccentric_photosphere, eval_kolb_mdot_thick_photosphere,
    eval_ritter_mdot_eccentric,
};
use crate::physics::mdot_implicit::{fortran_str_eq, ImplicitObjective};
use crate::step::extras::{BinaryExtras, DefaultBinaryExtras};
use crate::system::jdot::star_photosphere_radius_cm;
use crate::system::system::{BinaryCompanion, BinarySystem};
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

/// Binary state and hook results that `adjust_mdots`
/// (`binary/private/binary_mdot.f90:495-622`) reads besides the stars.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AdjustMdotsInputs {
    /// `b% CE_flag`.
    pub ce_flag: bool,
    /// `b% model_twins_flag`.
    pub model_twins_flag: bool,
    /// `(mdot_edd, mdot_edd_eta)` from `other_mdot_edd` when
    /// `use_other_mdot_edd` (`binary_mdot.f90:516-520`).
    pub other_mdot_edd: Option<(f64, f64)>,
    /// `wind_xfer_fraction(i)` from `other_binary_wind_transfer` for star
    /// `i = 1, 2` when `use_other_binary_wind_transfer`
    /// (`binary/private/binary_wind.f90:47-52, 66-71`).
    pub other_wind_xfer_fraction: [Option<f64>; 2],
    /// `(accretion_mode, acc_am_div_kep_am, accreted_material_j)` from
    /// `other_accreted_material_j` (`binary_mdot.f90:563-567`).
    pub other_accreted_material_j: Option<(i64, f64, Option<f64>)>,
    /// Accounting of the previous evaluation, for the values `adjust_mdots`
    /// leaves unchanged (`accretion_luminosity` of a twin companion,
    /// `accretion_mode` and `acc_am_div_kep_am` during a common envelope).
    pub prev: CoupledMdotAccounting,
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
    let species = src.species;
    let iso_names = src.iso_names[..species].to_vec();
    let xa_removed = src.aux.xa_removed[..species].to_vec();
    dst.with_internal_controls_diff(
        "binary_rlof:set_accretion_composition",
        "binary/private/binary_mdot.f90:set_accretion_composition",
        |c| {
            c.accrete_same_as_surface = false;
            c.accrete_given_mass_fractions = true;
            c.mix_wind.num_accretion_species = species;
            c.accretion_species_id = iso_names;
            c.accretion_species_xa = xa_removed;
        },
    );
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
        &AdjustMdotsInputs::default(),
    )
}

/// Intermediate values of `adjust_mdots` (`binary/private/binary_mdot.f90:495-622`)
/// carried between its stages, so that [`BinarySystem`] can run the
/// `use_other_*` hooks at upstream's points between them.
pub(crate) struct AdjustMdotsWork {
    mtransfer_rate: f64,
    donor_i: usize,
    acc_i: usize,
    m_d: f64,
    m_a: f64,
    r_d_phot: f64,
    r_a_phot_opt: Option<f64>,
    w_d: f64,
    w_a: f64,
    w_tr_d: f64,
    donor_net_mdot: f64,
    pub(crate) out: CoupledMdotAccounting,
}

/// Stage 1 of `adjust_mdots`: the stars' wind rates with the Tout & Eggleton
/// enhancement (`binary/private/binary_mdot.f90:522-528`), stored as each
/// star's `mstar_dot` as upstream's `Tout_enhance_wind` does
/// (`binary/private/binary_wind.f90:167`). The accretor is left alone when
/// `skip_accretor_implicit_wind` (`:526`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_mdots_stage_winds(
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    mut accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    donor_i: usize,
    rl: [f64; 2],
    star_b_r_cm: Option<[f64; 2]>,
    eccentricity: f64,
    trial_mtransfer_rate: f64,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
    skip_accretor_implicit_wind: bool,
) -> Result<AdjustMdotsWork, StarError> {
    let mtransfer_rate = if ignore_rlof {
        0.0
    } else {
        trial_mtransfer_rate
    };
    let (enh_d, b_d, enh_a, b_a) = if donor_i == 1 {
        (
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
        )
    } else {
        (
            ctrl.do_enhance_wind_2,
            ctrl.tout_b_wind_2,
            ctrl.do_enhance_wind_1,
            ctrl.tout_b_wind_1,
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

    donor.mstar_dot = w_d;
    if let (Some(acc), false) = (accretor_star, skip_accretor_implicit_wind) {
        acc.mstar_dot = w_a;
    }
    Ok(AdjustMdotsWork {
        mtransfer_rate,
        donor_i,
        acc_i,
        m_d,
        m_a,
        r_d_phot,
        r_a_phot_opt,
        w_d,
        w_a,
        w_tr_d: 0.0,
        donor_net_mdot: 0.0,
        out: CoupledMdotAccounting::default(),
    })
}

/// Stage 2 of `adjust_mdots`: wind transfer fractions
/// (`eval_wind_xfer_fractions`, `binary/private/binary_mdot.f90:533-547`)
/// and the stars' new `mstar_dot` (`:548-557`; during a common envelope only
/// the donor's, `:553`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_mdots_stage_transfer(
    work: &mut AdjustMdotsWork,
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    separation: f64,
    eccentricity: f64,
    skip_accretor_implicit_wind: bool,
    inputs: &AdjustMdotsInputs,
) -> Result<(), StarError> {
    let (donor_i, acc_i, m_d, m_a, r_d_phot, r_a_phot_opt, w_d, w_a) = (
        work.donor_i,
        work.acc_i,
        work.m_d,
        work.m_a,
        work.r_d_phot,
        work.r_a_phot_opt,
        work.w_d,
        work.w_a,
    );
    let mtransfer_rate = work.mtransfer_rate;
    let (do_wt_d, abh_d, bbh_d, maxf_d, do_wt_a, abh_a, bbh_a, maxf_a) =
        if donor_i == 1 {
            (
                ctrl.do_wind_mass_transfer_1,
                ctrl.wind_bh_alpha_1,
                ctrl.wind_bh_beta_1,
                ctrl.max_wind_transfer_fraction_1,
                ctrl.do_wind_mass_transfer_2,
                ctrl.wind_bh_alpha_2,
                ctrl.wind_bh_beta_2,
                ctrl.max_wind_transfer_fraction_2,
            )
        } else {
            (
                ctrl.do_wind_mass_transfer_2,
                ctrl.wind_bh_alpha_2,
                ctrl.wind_bh_beta_2,
                ctrl.max_wind_transfer_fraction_2,
                ctrl.do_wind_mass_transfer_1,
                ctrl.wind_bh_alpha_1,
                ctrl.wind_bh_beta_1,
                ctrl.max_wind_transfer_fraction_1,
            )
        };
    // `binary/private/binary_wind.f90:44-74`: star 1 transfers no wind for
    // twins, and `use_other_binary_wind_transfer` replaces Bondi-Hoyle.
    let (twins_d, twins_a) = (
        inputs.model_twins_flag && donor_i == 1,
        inputs.model_twins_flag && acc_i == 1,
    );
    let f_wt_d = if !do_wt_d || twins_d {
        0.0
    } else if let Some(f) = inputs.other_wind_xfer_fraction[donor_i - 1] {
        f
    } else if do_wt_d {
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
        Some(_) if !do_wt_a || twins_a => 0.0,
        Some(_) if inputs.other_wind_xfer_fraction[acc_i - 1].is_some() => {
            inputs.other_wind_xfer_fraction[acc_i - 1].unwrap_or(0.0)
        }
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
    donor.with_internal_controls_diff(
        "binary_mdot:prepare_coupled_mdots:use_accreted_material_j",
        "binary/private/binary_mdot.f90:548-550",
        |c| {
            c.mix_wind.use_accreted_material_j = false;
        },
    );
    donor.mstar_dot = donor_net_mdot;

    let fixed_xfer = 1.0
        - ctrl.mass_transfer_alpha
        - ctrl.mass_transfer_beta
        - ctrl.mass_transfer_delta;
    work.out = CoupledMdotAccounting {
        mdot_wind_intrinsic: [w_d, w_a],
        wind_xfer_fraction: [f_wt_d, f_wt_a],
        mdot_wind_transfer: [w_tr_d, w_tr_a],
        mdot_system_wind: [w_d - w_tr_d, w_a - w_tr_a],
        fixed_xfer_fraction: fixed_xfer,
        ..CoupledMdotAccounting::default()
    };
    work.w_tr_d = w_tr_d;
    work.donor_net_mdot = donor_net_mdot;
    // `binary/private/binary_mdot.f90:553-560`: the accretor star takes the
    // retained transfer (not during a common envelope or the implicit-wind
    // skip), with `accretion_mode = 0` and `acc_am_div_kep_am = 0`.
    if point_mass_state.is_none()
        && !inputs.ce_flag
        && !skip_accretor_implicit_wind
    {
        if let Some(acc) = accretor_star {
            acc.mstar_dot = -(mtransfer_rate * fixed_xfer + w_tr_d) + w_a;
        }
    }
    Ok(())
}

/// Stage 3 of `adjust_mdots`: accreted angular momentum, point-mass
/// retention, the common-envelope branch and the system losses
/// (`binary/private/binary_mdot.f90:562-620`).
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
pub(crate) fn adjust_mdots_stage_finish(
    work: AdjustMdotsWork,
    ctrl: &BinaryInlistControls,
    donor: &mut StarModel,
    mut accretor_star: Option<&mut StarModel>,
    point_mass_state: Option<(f64, f64)>,
    separation: f64,
    skip_accretor_implicit_wind: bool,
    inputs: &AdjustMdotsInputs,
) -> Result<CoupledMdotAccounting, StarError> {
    let AdjustMdotsWork {
        mtransfer_rate,
        m_d,
        m_a,
        r_a_phot_opt,
        w_a,
        w_tr_d,
        donor_net_mdot,
        mut out,
        ..
    } = work;
    let fixed_xfer = out.fixed_xfer_fraction;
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
            inputs,
        )?;
    } else if let (Some(acc), true) =
        (accretor_star.as_deref_mut(), inputs.ce_flag)
    {
        // `binary/private/binary_mdot.f90:597-603`: during a common envelope
        // the accretor keeps its own `mstar_dot`, and `accretion_mode`,
        // `acc_am_div_kep_am` and `accreted_material_j` are left as they were.
        out.accretion_mode = inputs.prev.accretion_mode;
        out.acc_am_div_kep_am = inputs.prev.acc_am_div_kep_am;
        out.accreted_material_j = acc.controls.mix_wind.accreted_material_j;
        out.accretion_luminosity = 0.0;
        if !skip_accretor_implicit_wind {
            acc.mstar_dot = w_a;
        }
        let _ = w_a;
        out.component_mdot = [donor_net_mdot, acc.mstar_dot];
        // `:605-608`: no system losses during a common envelope.
    } else if let Some(acc) = accretor_star {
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
            // Set in stage 2 (`binary/private/binary_mdot.f90:552-560`).
            let acc_net_mdot = acc.mstar_dot;
            let (j_acc, acc_mode, acc_ratio) = if let (true, Some((m, r, j))) =
                (ctrl.do_j_accretion, inputs.other_accreted_material_j)
            {
                (j.unwrap_or(acc.controls.mix_wind.accreted_material_j), m, r)
            } else if ctrl.do_j_accretion {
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
            let do_j_accretion = ctrl.do_j_accretion;
            let accreted_j = out.accreted_material_j;
            acc.with_internal_controls_diff(
                "binary_mdot:adjust_mdots_stage_finish:accreted_j",
                "binary/private/binary_mdot.f90:562-572",
                |c| {
                    c.mix_wind.use_accreted_material_j = do_j_accretion;
                    c.mix_wind.accreted_material_j = accreted_j;
                },
            );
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
    if point_mass_state.is_none() {
        // `binary/private/binary_mdot.f90:516-520`: with two stars only an
        // `other_mdot_edd` hook sets a nonzero `b% mdot_edd`.
        if let Some((edd, eta)) = inputs.other_mdot_edd {
            out.mdot_edd = edd;
            out.mdot_edd_eta = eta;
        }
    }
    Ok(out)
}

/// Evaluates `adjust_mdots` (`binary/private/binary_mdot.f90:495-622`) in its
/// three stages with hook results given in `inputs`, optionally skipping
/// accretor wind and accretion updates during implicit redos when
/// `s_accretor` hit `was_in_implicit_wind_limit` (`:526, 555`). When
/// `star_b_r_cm` (`[b% r(1), b% r(2)]`) is supplied by [`BinarySystem`],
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
    inputs: &AdjustMdotsInputs,
) -> Result<CoupledMdotAccounting, StarError> {
    let mut work = adjust_mdots_stage_winds(
        ctrl,
        donor,
        accretor_star.as_deref_mut(),
        point_mass_state,
        donor_i,
        rl,
        star_b_r_cm,
        eccentricity,
        trial_mtransfer_rate,
        ignore_rlof,
        extras,
        skip_accretor_implicit_wind,
    )?;
    adjust_mdots_stage_transfer(
        &mut work,
        ctrl,
        donor,
        accretor_star.as_deref_mut(),
        point_mass_state,
        separation,
        eccentricity,
        skip_accretor_implicit_wind,
        inputs,
    )?;
    adjust_mdots_stage_finish(
        work,
        ctrl,
        donor,
        accretor_star,
        point_mass_state,
        separation,
        skip_accretor_implicit_wind,
        inputs,
    )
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
    // `binary/private/binary_mdot.f90:641-651`: `"roche_lobe"` and any
    // unrecognised scheme transfer no mass.
    if fortran_str_eq(scheme, "roche_lobe") {
        println!(
            " mdot_scheme = roche_lobe not applicable for explicit scheme"
        );
        println!(" Not transferring mass");
        return Ok(0.0);
    } else if !fortran_str_eq(scheme, "Ritter")
        && !fortran_str_eq(scheme, "Kolb")
        && !fortran_str_eq(scheme, "Arras")
    {
        println!(" mdot_scheme = {scheme} not recognized");
        println!(" Not transferring mass");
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
    let mdot = if fortran_str_eq(scheme, "Arras") {
        match period_sec {
            Some(p) => eval_arras_mdot_thin_with_period(
                m_d, m_accretor, separation, p, r_d, rho0, t0, mu0,
            ),
            None => eval_arras_mdot_thin(
                m_d, m_accretor, separation, r_d, rho0, t0, mu0,
            ),
        }
    } else if fortran_str_eq(scheme, "Kolb") {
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
    } else if fortran_str_eq(scheme, "Ritter") {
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
        0.0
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
    inputs: &AdjustMdotsInputs,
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
    let pm = match inputs.other_mdot_edd {
        Some((edd, eta)) => eval_point_mass_retention_with_edd(
            edd,
            eta,
            ctrl.limit_retention_by_mdot_edd,
            ctrl.use_radiation_corrected_transfer_rate,
            mtransfer_rate,
            w_tr_d,
            ctrl.mass_transfer_alpha,
            ctrl.mass_transfer_beta,
            ctrl.mass_transfer_delta,
        ),
        None => eval_point_mass_edd_and_retention(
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
        ),
    };
    if inputs.ce_flag {
        // `binary/private/binary_mdot.f90:597-603, 605-608`: during a common
        // envelope the point mass accretes nothing and nothing leaves the
        // system; `mdot_edd` and `mdot_edd_eta` are still evaluated (`:516`).
        out.mdot_edd = pm.mdot_edd;
        out.mdot_edd_eta = pm.mdot_edd_eta;
        out.accretion_luminosity = 0.0;
        out.component_mdot = [donor_net_mdot, 0.0];
        out.accretion_mode = inputs.prev.accretion_mode;
        out.acc_am_div_kep_am = inputs.prev.acc_am_div_kep_am;
        return Ok(());
    }
    if inputs.model_twins_flag {
        // `binary/private/binary_mdot.f90:577-579`: a twin companion skips the
        // retention block, so `component_mdot(a_i)` (set from the donor in
        // `binary_evolve_step`) and `accretion_luminosity` keep their values;
        // `:609-614` then uses `mass_transfer_beta` for the accretor.
        out.mdot_edd = pm.mdot_edd;
        out.mdot_edd_eta = pm.mdot_edd_eta;
        out.accretion_luminosity = inputs.prev.accretion_luminosity;
        out.component_mdot = [donor_net_mdot, inputs.prev.component_mdot[1]];
        if mtransfer_rate + w_tr_d < 0.0 {
            out.mdot_system_transfer = [
                mtransfer_rate * ctrl.mass_transfer_alpha,
                mtransfer_rate * ctrl.mass_transfer_beta,
            ];
            out.mdot_system_cct = mtransfer_rate * ctrl.mass_transfer_delta;
        }
        return Ok(());
    }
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

impl BinarySystem {
    /// `eval_wind_xfer_fractions` (`binary/private/binary_wind.f90:31-77`;
    /// public as `binary_eval_wind_xfer_fractions`,
    /// `binary/public/binary_lib.f90`): sets
    /// `last_mdot.wind_xfer_fraction` for each star that is not a point mass
    /// from `b% m`, `b% r`, the separation and the eccentricity, and returns
    /// it. A point mass keeps its previous value.
    ///
    /// # Errors
    /// Propagates `other_binary_wind_transfer` errors.
    pub fn eval_wind_xfer_fractions(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<[f64; 2], StarError> {
        for s_i in 1..=2_usize {
            if self.point_mass_i == s_i {
                continue;
            }
            let (do_wt, alpha, beta, max_xfer) = if s_i == 1 {
                (
                    self.controls.do_wind_mass_transfer_1
                        && !self.model_twins_flag,
                    self.controls.wind_bh_alpha_1,
                    self.controls.wind_bh_beta_1,
                    self.controls.max_wind_transfer_fraction_1,
                )
            } else {
                (
                    self.controls.do_wind_mass_transfer_2,
                    self.controls.wind_bh_alpha_2,
                    self.controls.wind_bh_beta_2,
                    self.controls.max_wind_transfer_fraction_2,
                )
            };
            let f = if !do_wt {
                0.0
            } else if self.controls.use_other_binary_wind_transfer {
                extras.other_binary_wind_transfer(self, s_i)?
            } else {
                let m = self.star_b_m_g;
                eval_bondi_hoyle_wind_fraction(
                    m[s_i - 1],
                    m[2 - s_i],
                    self.star_b_r_cm[s_i - 1],
                    self.separation,
                    self.eccentricity,
                    alpha,
                    beta,
                    max_xfer,
                )
            };
            self.last_mdot.wind_xfer_fraction[s_i - 1] = f;
        }
        Ok(self.last_mdot.wind_xfer_fraction)
    }

    /// `adjust_mdots` (`binary/private/binary_mdot.f90:495-622`) for a trial
    /// with rate `trial_mdot`, calling the `use_other_mdot_edd`,
    /// `use_other_binary_wind_transfer` and `use_other_accreted_material_j`
    /// hooks where upstream calls them: before the winds are adjusted
    /// (`:516-520`), after `Tout_enhance_wind` has set the stars' wind
    /// `mstar_dot` (`:522-534`), and after the stars' new `mstar_dot` with
    /// `accretion_mode = 0` and `acc_am_div_kep_am = 0` (`:553-567`).
    /// `skip_accretor` is the implicit-wind skip of `:526, 555`.
    ///
    /// # Errors
    /// Propagates hook and stage errors.
    pub(crate) fn adjust_mdots_for_trial(
        &mut self,
        extras: &mut dyn BinaryExtras,
        point_mass_state: Option<(f64, f64)>,
        trial_mdot: f64,
        skip_accretor: bool,
    ) -> Result<CoupledMdotAccounting, StarError> {
        let mut inputs = AdjustMdotsInputs {
            ce_flag: self.ce_flag,
            model_twins_flag: self.model_twins_flag,
            prev: self.last_mdot,
            ..AdjustMdotsInputs::default()
        };
        // `:513-514`.
        let fixed_xfer = 1.0
            - self.controls.mass_transfer_alpha
            - self.controls.mass_transfer_beta
            - self.controls.mass_transfer_delta;
        self.fixed_xfer_fraction = fixed_xfer;
        self.last_mdot.fixed_xfer_fraction = fixed_xfer;
        // `:516-520`.
        if self.controls.use_other_mdot_edd {
            let (edd, eta) = extras.other_mdot_edd(self)?;
            self.last_mdot.mdot_edd = edd;
            self.last_mdot.mdot_edd_eta = eta;
            inputs.other_mdot_edd = Some((edd, eta));
        }
        let star_b_r = self.star_b_r_cm();
        let ignore_rlof = self.ignore_rlof_flag;
        let mut work = {
            let acc = match &mut self.companion {
                BinaryCompanion::PointMass { .. } => None,
                BinaryCompanion::Star(s2) => Some(&mut **s2),
            };
            adjust_mdots_stage_winds(
                &self.controls,
                &mut self.donor,
                acc,
                point_mass_state,
                self.donor_i,
                self.rl,
                Some(star_b_r),
                self.eccentricity,
                trial_mdot,
                ignore_rlof,
                extras,
                skip_accretor,
            )?
        };
        // `binary/private/binary_wind.f90:43-74`, called at `:533`.
        if self.controls.use_other_binary_wind_transfer {
            for s_i in 1..=2_usize {
                let do_wt = if s_i == 1 {
                    self.controls.do_wind_mass_transfer_1
                        && !self.model_twins_flag
                } else {
                    self.controls.do_wind_mass_transfer_2
                };
                if self.point_mass_i != s_i && do_wt {
                    let f = extras.other_binary_wind_transfer(self, s_i)?;
                    self.last_mdot.wind_xfer_fraction[s_i - 1] = f;
                    inputs.other_wind_xfer_fraction[s_i - 1] = Some(f);
                }
            }
        }
        {
            let acc = match &mut self.companion {
                BinaryCompanion::PointMass { .. } => None,
                BinaryCompanion::Star(s2) => Some(&mut **s2),
            };
            adjust_mdots_stage_transfer(
                &mut work,
                &self.controls,
                &mut self.donor,
                acc,
                point_mass_state,
                self.separation,
                self.eccentricity,
                skip_accretor,
                &inputs,
            )?;
        }
        // `:556-567`.
        if self.point_mass_i == 0
            && !self.ce_flag
            && !skip_accretor
            && self.controls.do_j_accretion
            && self.controls.use_other_accreted_material_j
        {
            let mut seen = work.out;
            seen.mdot_edd = self.last_mdot.mdot_edd;
            seen.mdot_edd_eta = self.last_mdot.mdot_edd_eta;
            seen.accretion_mode = 0;
            seen.acc_am_div_kep_am = 0.0;
            self.last_mdot = seen;
            inputs.other_accreted_material_j =
                Some(extras.other_accreted_material_j(self)?);
        }
        let acc = match &mut self.companion {
            BinaryCompanion::PointMass { .. } => None,
            BinaryCompanion::Star(s2) => Some(&mut **s2),
        };
        adjust_mdots_stage_finish(
            work,
            &self.controls,
            &mut self.donor,
            acc,
            point_mass_state,
            self.separation,
            skip_accretor,
            &inputs,
        )
    }

    /// `rlo_mdot` (`binary/private/binary_mdot.f90:624-683`) on the current
    /// donor and orbit, in $\mathrm{g\,s^{-1}}$.
    ///
    /// # Errors
    /// Propagates errors reading the donor's cached photosphere.
    pub(crate) fn rlo_mdot(&self) -> Result<f64, StarError> {
        eval_scheme_explicit_mdot_with_period(
            &self.controls.mdot_scheme,
            &self.donor,
            self.accretor_mass_g(),
            self.rl[0],
            self.separation,
            self.period,
            self.eccentricity,
            self.controls.anomaly_steps,
        )
    }

    /// The explicit rate `binary_check_model` takes from `rlo_mdot` or
    /// `other_rlo_mdot` (`binary/private/binary_evolve.f90:423-436`);
    /// `Ok(None)` when the hook fails, which upstream turns into `retry`.
    ///
    /// # Errors
    /// Propagates [`Self::rlo_mdot`] errors.
    pub(crate) fn explicit_rlo_mdot_for_check(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<Option<f64>, StarError> {
        if self.controls.use_other_rlo_mdot {
            match extras.other_rlo_mdot(self) {
                Ok(m) => Ok(Some(m)),
                Err(e) => {
                    println!(" failed in other rlo_mdot: {e}");
                    Ok(None)
                }
            }
        } else {
            self.rlo_mdot().map(Some)
        }
    }

    /// Selects the `check_implicit_rlo` branch and evaluates its inputs
    /// (`binary/private/binary_mdot.f90:88-169`): the
    /// `other_implicit_function_to_solve` hook, `"roche_lobe"`, `"contact"`,
    /// or the explicit rate from `CE_rlo_mdot`, `rlo_mdot` or
    /// `other_rlo_mdot`. `Ok(None)` stands for a failed hook, which upstream
    /// turns into `retry` (`:91-95, 150-168`).
    ///
    /// # Errors
    /// Propagates [`Self::rlo_mdot`] and `CE_rlo_mdot` errors.
    pub(crate) fn implicit_objective(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<Option<ImplicitObjective>, StarError> {
        let scheme = self.controls.mdot_scheme.clone();
        if self.controls.use_other_implicit_function_to_solve {
            // `function_to_solve` is an unset local real. The reference
            // object stores the signalling NaN `7FF4000000000000`
            // (`.LC22`, `.rodata.cst8+0x58`) into its stack slot in the
            // prologue (`binary_mdot.o:0x3889-0x38b2`, slot `0x50(%rsp)`,
            // the second argument of the hook call at `0x3977`) under
            // `-finit-real=snan` (#1491); `use_sum` and `detached` are
            // `.false.` (`:56-57`).
            let mut function_to_solve = f64::from_bits(0x7FF4_0000_0000_0000);
            let mut use_sum = false;
            let mut detached = false;
            if let Err(e) = extras.other_implicit_function_to_solve(
                self,
                &mut function_to_solve,
                &mut use_sum,
                &mut detached,
            ) {
                println!(" failed in other_implicit_function_to_solve: {e}");
                return Ok(None);
            }
            return Ok(Some(ImplicitObjective::Other {
                function_to_solve,
                use_sum,
                detached,
            }));
        }
        if fortran_str_eq(&scheme, "roche_lobe")
            && !self.controls.use_other_rlo_mdot
        {
            return Ok(Some(ImplicitObjective::RocheLobe));
        }
        if fortran_str_eq(&scheme, "contact")
            && !self.controls.use_other_rlo_mdot
            && !self.ce_flag
        {
            return Ok(Some(ImplicitObjective::Contact));
        }
        let explicit_mdot = if self.ce_flag {
            match self.eval_ce_rlo_mdot(extras) {
                Ok(m) => m,
                Err(e) => {
                    println!(" failed in CE_rlo_mdot: {e}");
                    return Ok(None);
                }
            }
        } else if !self.controls.use_other_rlo_mdot {
            self.rlo_mdot()?
        } else {
            match extras.other_rlo_mdot(self) {
                Ok(m) => m,
                Err(e) => {
                    println!(" failed in other_rlo_mdot: {e}");
                    return Ok(None);
                }
            }
        };
        Ok(Some(ImplicitObjective::Explicit(explicit_mdot)))
    }
}
