// SPDX-License-Identifier: GPL-3.0-or-later
//! Tidal spin-orbit synchronization, post-step angular-momentum mixing,
//! and gyration/convective-envelope helpers
//! (`binary/private/binary_tides.f90:35-456` and
//! `run_binary_support.f90:319-340`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{MixingType, MSUN, PI, RSUN};
use spyres_interp1d::interp_4_to_1;
use spyres_math::{exp, pow, pow2};
use spyres_star::{
    apply_uniform_rotation, cached_photosphere_info, BinaryOtherTorqueHook,
    StarError, StarModel,
};

use crate::physics::jdot_tides::{
    eval_k_div_t_convective, eval_tsync, hut_f2, hut_f5, upstream_tidal_qratio,
};
use crate::physics::mdot_implicit::fortran_str_eq;

/// Evaluates dimensionless squared gyration radius $r_{\mathrm{gyr}}^2 = I_* / (M_* R_{\mathrm{phot}}^2)$
/// (`binary/private/binary_tides.f90:355-359`) using explicit binary mass `m_star` (g)
/// and photospheric radius `r_phot_cm` (cm).
#[must_use]
pub(crate) fn eval_star_r_gyr_sq_with_mr(
    star: &StarModel,
    m_star: f64,
    r_phot_cm: f64,
) -> f64 {
    let mut i_tot = 0.0_f64;
    for k in 0..star.nz {
        let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
        let i_k = star.aux.i_rot.get(k).copied().unwrap_or(0.0);
        i_tot += dm_k * i_k;
    }
    i_tot / (m_star * r_phot_cm * r_phot_cm)
}

/// Estimates outer convective envelope mass ($M_\odot$) and radial thickness ($R_\odot$)
/// for Hurley et al. (2002) convective-envelope tidal dissipation (`binary_tides.f90:418-427`)
/// using explicit `r_phot_cm` (`b% r(i)`).
#[must_use]
pub(crate) fn eval_convective_envelope_mass_and_size_with_rphot(
    star: &StarModel,
    r_phot_cm: f64,
) -> (f64, f64) {
    if star.nz == 0 {
        return (0.0, 0.0);
    }
    let m_top = star.m.first().copied().unwrap_or(star.mstar);
    let r_top = star.r[0];
    let rho_top = star.rho[0];
    let mut m_env = m_top / MSUN;
    let mut r_env = r_top / RSUN;
    for k in 0..star.nz {
        let is_conv = star
            .mixing_type
            .get(k)
            .copied()
            .map_or(star.gradr[k] > star.grada[k], |mt| {
                mt == MixingType::ConvectiveMixing
            });
        if !is_conv && star.rho[k] > 1.0e5 * rho_top {
            r_env = (r_phot_cm - star.r[k]) / RSUN;
            m_env = (m_top - star.m[k]) / MSUN;
            break;
        }
    }
    (m_env, r_env)
}

/// Synchronizes a stellar model uniformly to orbital period `period_sec` (s) at
/// startup (`do_initial_orbit_sync_{1,2}` in `run_binary_support.f90:319-340`).
///
/// When rotation is already enabled on the star, relaxes $\Omega$ smoothly via
/// [`spyres_star::relax_uniform_omega`] (`star_relax_uniform_omega` with
/// upstream defaults `num_steps_to_relax_rotation = 100`,
/// `relax_omega_max_yrs_dt = 1e9`), matching MESA `26.4.1`.
pub fn apply_initial_orbit_sync(
    star: &mut StarModel,
    period_sec: f64,
) -> Result<(), StarError> {
    if period_sec <= 0.0 {
        return Ok(());
    }
    let target_omega = 2.0 * PI / period_sec;
    if star.controls.rotation_flag {
        spyres_star::relax_uniform_omega(star, target_omega, 100, 1.0e9)?;
    } else {
        star.controls.rotation_flag = true;
        // Upstream `star_set_uniform_omega` -> `set_uniform_omega`
        // (`binary/private/run_binary_support.f90:319-339`,
        // `star/public/star_lib.f90:1664-1670`,
        // `star/private/hydro_rotation.f90:492-535`);
        // `apply_uniform_rotation` already calls
        // `use_xh_to_update_i_rot_and_j_rot` and `set_rotation_info(star, false)`.
        apply_uniform_rotation(star, target_omega);
    }
    Ok(())
}

/// User replacements of `get_tsync` and `sync_spin_to_orbit`
/// (`other_tsync`, `other_sync_spin_to_orbit` in
/// `binary/private/binary_tides.f90:86-90, 162-168`), called from inside
/// the star's solver through the spin-orbit torque hook. The defaults are
/// upstream's null routines.
pub trait BinaryTidesOtherHooks: Send + Sync {
    /// `other_tsync`, returning `t_sync` (s). The default is
    /// `null_other_tsync` (`binary/other/mod_other_tsync.f90`).
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    #[allow(clippy::too_many_arguments)]
    fn other_tsync(
        &self,
        star: &StarModel,
        sync_type: &str,
        ftid: f64,
        qratio: f64,
        m: f64,
        r_phot: f64,
        osep: f64,
    ) -> Result<f64, StarError> {
        Ok(crate::other::tsync::null_other_tsync(
            star, sync_type, ftid, qratio, m, r_phot, osep,
        ))
    }

    /// `other_sync_spin_to_orbit`, which adds its torque to
    /// `star.aux.extra_jdot`. The default is `null_other_sync_spin_to_orbit`
    /// (`binary/other/mod_other_sync_spin_to_orbit.f90`).
    ///
    /// # Errors
    /// An error plays the role of upstream `ierr /= 0`.
    #[allow(clippy::too_many_arguments)]
    fn other_sync_spin_to_orbit(
        &self,
        star: &mut StarModel,
        nz: usize,
        osep: f64,
        qratio: f64,
        rl: f64,
        dt_next: f64,
        ftid: f64,
        sync_type: &str,
        sync_mode: &str,
    ) -> Result<(), StarError> {
        let msgs =
            crate::other::sync_spin_to_orbit::null_other_sync_spin_to_orbit(
                star, nz, osep, qratio, rl, dt_next, ftid, sync_type, sync_mode,
            )?;
        for m in msgs {
            println!(" {m}");
        }
        Ok(())
    }
}

/// The upstream null `other_tsync` and `other_sync_spin_to_orbit` routines.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullBinaryTidesOtherHooks;

impl BinaryTidesOtherHooks for NullBinaryTidesOtherHooks {}

/// Shared handle to the [`BinaryTidesOtherHooks`] of a binary; empty means
/// no hook is installed, so `use_other_tsync` or `use_other_sync_spin_to_orbit`
/// fails loudly.
#[derive(Clone, Default)]
pub struct BinaryTidesOtherHandle(pub Option<Arc<dyn BinaryTidesOtherHooks>>);

impl std::fmt::Debug for BinaryTidesOtherHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "BinaryTidesOtherHandle(custom)"
        } else {
            "BinaryTidesOtherHandle(null)"
        })
    }
}

/// Evaluates exact stellar spin angular momentum removed during mass loss
/// (`s% angular_momentum_removed` in `star/private/adjust_mass.f90:527-552, 1508-1569`),
/// matching [`spyres_star::mesh::adjust_mass::do_adjust_mass_step`].
#[must_use]
pub(crate) fn eval_star_am_removed_post_step(star: &StarModel) -> f64 {
    if !star.controls.rotation_flag || star.mstar_dot >= 0.0 || star.nz == 0 {
        return 0.0;
    }
    let mass_lost = star.mstar_old - star.mstar;
    if mass_lost <= 0.0
        || star.dq_old.len() != star.nz
        || star.aux.j_rot_old.len() != star.nz
    {
        return 0.0;
    }
    let xm_old = star.mstar_old - star.m_center;
    let nz = star.nz;
    let mut dm00 = 0.0_f64;
    let mut dm_sum = 0.0_f64;
    let mut j_removed = 0.0_f64;
    for k in 0..nz {
        let dmm1 = dm00;
        dm00 = xm_old * star.dq_old[k];
        let mut dm_k = if k + 1 == nz {
            0.5 * dmm1 + dm00
        } else {
            0.5 * (dmm1 + dm00)
        };
        if dm_sum + dm_k >= mass_lost {
            dm_k = mass_lost - dm_sum;
            j_removed += dm_k * star.aux.j_rot_old[k];
            break;
        }
        dm_sum += dm_k;
        j_removed += dm_k * star.aux.j_rot_old[k];
    }
    let mw = &star.controls.mix_wind;
    if mw.do_adjust_j_lost {
        let f_adj = mw.adjust_j_fraction;
        f_adj * mass_lost * star.aux.j_rot_old[0] + (1.0 - f_adj) * j_removed
    } else {
        j_removed
    }
}

/// Coupling parameters passed to `sync_spin_to_orbit`
/// (`binary/private/binary_tides.f90:93-271`).
struct SyncSpinOrbitParams<'a> {
    sync_type: &'a str,
    sync_mode: &'a str,
    f_tid: f64,
    tidal_reduction: f64,
    m_star: f64,
    r_phot_cm: f64,
    l_phot_lsun: f64,
    omega_avg_surf: f64,
    m_companion: f64,
    is_donor: bool,
    rl_cm: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    dt_next: f64,
    /// `Some` when `use_other_tsync` (`binary_tides.f90:162-168`).
    other_tsync: Option<&'a dyn BinaryTidesOtherHooks>,
}

/// Evaluates `sync_spin_to_orbit` (`binary/private/binary_tides.f90:93-254`),
/// returning `Ok(None)` on upstream early returns or `Ok(Some((t_sync, delta_j)))`.
fn eval_sync_spin_to_orbit_delta_j(
    star: &StarModel,
    p: &SyncSpinOrbitParams<'_>,
) -> Result<Option<(f64, Vec<f64>)>, StarError> {
    let nz = star.nz;
    // `qratio = b% m(b% a_i) / b% m(b% d_i)`, inverted for the accretor
    // (`binary/private/binary_tides.f90:66-72, 406-414`): for the accretor
    // this is `1/(m_a/m_d)`, which can differ from `m_d/m_a` in the last bit.
    let qratio = if p.is_donor {
        upstream_tidal_qratio(p.m_star, p.m_companion, true)
    } else {
        upstream_tidal_qratio(p.m_companion, p.m_star, false)
    };
    // `binary/private/binary_tides.f90:129-134` early returns.
    if p.separation <= 0.0
        || qratio <= 0.0
        || p.rl_cm <= 0.0
        || p.dt_next <= 0.0
        || p.f_tid <= 0.0
        || fortran_str_eq(p.sync_type, "None")
    {
        return Ok(None);
    }

    let omega_orb = 2.0 * PI / p.period;
    let j_sync: Vec<f64> = (0..nz)
        .map(|k| omega_orb * star.aux.i_rot.get(k).copied().unwrap_or(0.0))
        .collect();

    if fortran_str_eq(p.sync_type, "Instantaneous") {
        let delta_j = (0..nz).map(|k| star.j_rot[k] - j_sync[k]).collect();
        return Ok(Some((0.0, delta_j)));
    }

    // `binary/private/binary_tides.f90:160-168`: `get_tsync` or
    // `other_tsync`.
    let t_sync = if let Some(hooks) = p.other_tsync {
        hooks.other_tsync(
            star,
            p.sync_type,
            p.f_tid,
            qratio,
            p.m_star,
            p.r_phot_cm,
            p.separation,
        )?
    } else if fortran_str_eq(p.sync_type, "Orb_period") {
        p.period / p.f_tid
    } else if fortran_str_eq(p.sync_type, "Hut_conv")
        || fortran_str_eq(p.sync_type, "Hut_rad")
    {
        let prescription = if fortran_str_eq(p.sync_type, "Hut_conv") {
            "Hut_conv"
        } else {
            "Hut_rad"
        };
        let k_div_t = eval_star_k_div_t_with_state(
            star,
            p.m_star,
            p.r_phot_cm,
            p.l_phot_lsun,
            p.omega_avg_surf,
            prescription,
            p.tidal_reduction,
            qratio,
            p.separation,
            p.period,
        )?;
        let r_gyr_sq = eval_star_r_gyr_sq_with_mr(star, p.m_star, p.r_phot_cm);
        eval_tsync(
            k_div_t,
            qratio,
            r_gyr_sq,
            p.r_phot_cm,
            p.separation,
            p.f_tid,
        )
    } else {
        // `binary/private/binary_tides.f90:379-383`: `ierr = -1`.
        return Err(StarError::InvalidInput(format!(
            "unrecognized sync_type {} (binary/private/binary_tides.f90:381)",
            p.sync_type
        )));
    };

    let delta_j = if fortran_str_eq(p.sync_mode, "Uniform") {
        let a1 = hut_f2(p.eccentricity);
        let a2 = pow(1.0 - p.eccentricity * p.eccentricity, 1.5)
            * hut_f5(p.eccentricity);
        let factor = 1.0 - exp(-a2 * p.dt_next / t_sync);
        (0..nz)
            .map(|k| factor * (star.j_rot[k] - a1 / a2 * j_sync[k]))
            .collect()
    } else if fortran_str_eq(p.sync_mode, "tdyn_div_tkh") {
        eval_tdyn_div_tkh_delta_j(star, &j_sync, t_sync, p.dt_next)?
    } else {
        // `binary/private/binary_tides.f90:246-252`.
        println!(" sync_mode = {} not recognized", p.sync_mode);
        println!(" not doing tides");
        vec![0.0; nz]
    };
    Ok(Some((t_sync, delta_j)))
}

/// [`BinaryOtherTorqueHook`] implementing upstream `sync_spin_orbit_torque`
/// (`binary/private/binary_tides.f90:35-271`) inside `do_solve_omega_mix`
/// (`star/private/solve_omega_mix.f90:90-97`).
#[derive(Debug, Clone)]
pub(crate) struct BinarySpinOrbitTorqueHook {
    pub do_tidal_sync: bool,
    pub doing_first_model_of_run: bool,
    pub is_star_1: bool,
    /// Whether this star is the donor (`is_donor(b, s)`), which decides how
    /// upstream forms `qratio` (`binary/private/binary_tides.f90:66-72`).
    pub is_donor: bool,
    pub model_twins_flag: bool,
    pub separation: f64,
    pub period: f64,
    pub eccentricity: f64,
    pub rlr: f64,
    pub m_star: f64,
    pub m_companion: f64,
    pub r_phot: f64,
    /// Prior end-of-step/relax surface-averaged $\Omega$ (`s% omega_avg_surf`),
    /// matching `binary_tides.f90:430-431` where `s% omega_avg_surf` updates at
    /// `relax`/`report`/`select_mdot_action` rather than inside `do_solve_omega_mix`.
    /// An implicit-wind redo inside a single star step does not refresh this
    /// binary-side snapshot (`#160`; unused by `Hut_rad`).
    pub omega_avg_surf: f64,
    pub f_tid: f64,
    pub sync_type: String,
    pub sync_mode: String,
    pub tidal_reduction: f64,
    pub t_sync_cells: Arc<[AtomicU64; 2]>,
    /// `use_other_tsync`.
    pub use_other_tsync: bool,
    /// `use_other_sync_spin_to_orbit`.
    pub use_other_sync_spin_to_orbit: bool,
    /// The hooks for the two switches above.
    pub other: BinaryTidesOtherHandle,
}

impl BinaryOtherTorqueHook for BinarySpinOrbitTorqueHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        if !self.do_tidal_sync {
            return Ok(());
        }
        let dt_next = model.dt;
        if self.use_other_sync_spin_to_orbit {
            // `binary/private/binary_tides.f90:85-87`.
            let hooks = self.other.0.as_deref().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "use_other_sync_spin_to_orbit = .true. requires an \
                     installed other_tides (other_sync_spin_to_orbit) hook \
                     (binary/private/binary_tides.f90:85-87)",
                ))
            })?;
            let qratio = if self.is_donor {
                upstream_tidal_qratio(self.m_star, self.m_companion, true)
            } else {
                upstream_tidal_qratio(self.m_companion, self.m_star, false)
            };
            let nz = model.nz;
            return hooks.other_sync_spin_to_orbit(
                model,
                nz,
                self.separation,
                qratio,
                self.rlr,
                dt_next,
                self.f_tid,
                &self.sync_type,
                &self.sync_mode,
            );
        }
        let other_tsync = if self.use_other_tsync {
            Some(self.other.0.as_deref().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "use_other_tsync = .true. requires an installed \
                     other_tides (other_tsync) hook \
                     (binary/private/binary_tides.f90:170-172)",
                ))
            })?)
        } else {
            None
        };
        // `binary/private/binary_tides.f90:429` reads cached `s% L_phot`.
        let l_phot_lsun = cached_photosphere_info(model)?.l_lsun;
        let params = SyncSpinOrbitParams {
            sync_type: self.sync_type.as_str(),
            sync_mode: self.sync_mode.as_str(),
            f_tid: self.f_tid,
            tidal_reduction: self.tidal_reduction,
            m_star: self.m_star,
            r_phot_cm: self.r_phot,
            l_phot_lsun,
            omega_avg_surf: self.omega_avg_surf,
            m_companion: self.m_companion,
            is_donor: self.is_donor,
            rl_cm: self.rlr,
            separation: self.separation,
            period: self.period,
            eccentricity: self.eccentricity,
            dt_next,
            other_tsync,
        };
        let Some((t_sync, delta_j)) =
            eval_sync_spin_to_orbit_delta_j(model, &params)?
        else {
            return Ok(());
        };
        let slot = usize::from(!self.is_star_1);
        self.t_sync_cells[slot].store(t_sync.to_bits(), Ordering::Relaxed);
        if self.is_star_1 && self.model_twins_flag {
            self.t_sync_cells[1].store(t_sync.to_bits(), Ordering::Relaxed);
        }
        if !self.doing_first_model_of_run {
            for (ej, &dj) in
                model.aux.extra_jdot.iter_mut().take(model.nz).zip(&delta_j)
            {
                *ej -= dj / dt_next;
            }
        }
        Ok(())
    }
}

/// Face interpolation matching `star_interp_val_to_pt`
/// (`star/private/star_utils.f90:779-811`).
fn interp_val_to_face(
    vals: &[f64],
    dq: &[f64],
    k: usize,
) -> Result<f64, StarError> {
    let sz = vals.len();
    if k >= sz || dq.len() < sz {
        return Err(StarError::InvalidInput(format!(
            "interp_val_to_face index {k} out of bounds for vals.len()={sz}, dq.len()={} (star/private/star_utils.f90:787)",
            dq.len()
        )));
    }
    if k == 0 {
        return Ok(vals[0]);
    }
    if k >= 2 && k + 1 < sz {
        return interp_4_to_1(
            0.5 * (dq[k - 2] + dq[k - 1]),
            0.5 * (dq[k - 1] + dq[k]),
            0.5 * (dq[k] + dq[k + 1]),
            0.5 * dq[k - 2] + dq[k - 1],
            vals[k - 2],
            vals[k - 1],
            vals[k],
            vals[k + 1],
        )
        .map_err(|e| {
            StarError::InvalidInput(format!(
                "interp_val_to_pt (star/private/star_utils.f90:808): {e}"
            ))
        });
    }
    Ok((vals[k] * dq[k - 1] + vals[k - 1] * dq[k]) / (dq[k - 1] + dq[k]))
}

fn eval_tdyn_div_tkh_delta_j(
    star: &StarModel,
    j_sync: &[f64],
    t_sync: f64,
    dt_next: f64,
) -> Result<Vec<f64>, StarError> {
    let nz = star.nz;
    let mut tdyn_div_tkh = vec![0.0_f64; nz];
    let mut delta_total_j = 0.0_f64;
    for k in 0..nz {
        let rho_f = interp_val_to_face(&star.rho, &star.dq, k)?;
        let cv_f = interp_val_to_face(&star.cv, &star.dq, k)?;
        let t_f = interp_val_to_face(&star.t, &star.dq, k)?;
        let cs_f = interp_val_to_face(&star.csound, &star.dq, k)?;
        let tkh =
            4.0 * PI * star.r[k] * star.r[k] * rho_f * cv_f * t_f / star.lum[k];
        let tdyn = 1.0 / cs_f;
        tdyn_div_tkh[k] = tdyn / tkh;
        let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
        delta_total_j += (star.j_rot[k] - j_sync[k]).abs() * dm_k;
    }
    delta_total_j *= 1.0 - exp(-dt_next / t_sync);
    let mut layers_in_sync = vec![false; nz];
    let mut delta_j = vec![0.0_f64; nz];
    let mut num_sync_layers = 0_usize;
    loop {
        let (mut sum_j_sync, mut sum_j_non_sync) = (0.0_f64, 0.0_f64);
        for k in 0..nz {
            let dj = star.j_rot[k] - j_sync[k];
            delta_j[k] = dj;
            let dm_k = star.dm_bar.get(k).copied().unwrap_or(star.dm[k]);
            if layers_in_sync[k] {
                sum_j_sync += dm_k * dj.abs();
            } else {
                // `binary/private/binary_tides.f90:223`:
                // `pow2(tdyn_div_tkh(k))`.
                sum_j_non_sync += dm_k * dj.abs() * pow2(tdyn_div_tkh[k]);
            }
        }
        let ff = (delta_total_j - sum_j_sync) / sum_j_non_sync;
        for k in 0..nz {
            if layers_in_sync[k] {
                continue;
            }
            let dj_full = star.j_rot[k] - j_sync[k];
            // `binary/private/binary_tides.f90:234, 236`:
            // `pow2(tdyn_div_tkh(k))`; `binary_tides.o:0x1e20, 0x1e9a`:
            // `dj_full` in `%xmm1` (DST), `scaled` in `%xmm0` (SRC).
            let scaled = dj_full * pow2(tdyn_div_tkh[k]) * ff;
            let next_dj = if dj_full >= 0.0 {
                f_min_mesa(dj_full, scaled)
            } else {
                f_max_mesa(dj_full, scaled)
            };
            delta_j[k] = next_dj;
            if next_dj == dj_full {
                layers_in_sync[k] = true;
            }
        }
        let new_sync_count = layers_in_sync.iter().filter(|&&b| b).count();
        if new_sync_count == num_sync_layers {
            break;
        }
        num_sync_layers = new_sync_count;
    }
    Ok(delta_j)
}

#[allow(clippy::too_many_arguments)]
fn eval_star_k_div_t_with_state(
    star: &StarModel,
    m_star: f64,
    r_phot_cm: f64,
    l_phot_lsun: f64,
    omega_surf: f64,
    prescription: &str,
    tidal_reduction: f64,
    qratio: f64,
    separation: f64,
    period: f64,
) -> Result<f64, StarError> {
    if prescription.eq_ignore_ascii_case("Hut_rad") {
        Ok(crate::physics::jdot_tides::eval_k_div_t_radiative_q(
            m_star, qratio, r_phot_cm, separation,
        ))
    } else if prescription.eq_ignore_ascii_case("Hut_conv") {
        let (m_env_msun, r_env_rsun) =
            eval_convective_envelope_mass_and_size_with_rphot(star, r_phot_cm);
        Ok(eval_k_div_t_convective(
            m_star / MSUN,
            m_env_msun,
            r_phot_cm / RSUN,
            r_env_rsun,
            l_phot_lsun,
            period,
            omega_surf,
            tidal_reduction,
        ))
    } else if prescription.eq_ignore_ascii_case("None") {
        Ok(0.0)
    } else {
        Err(StarError::InvalidInput(format!(
            "unrecognized tidal prescription '{prescription}'"
        )))
    }
}

#[doc(hidden)]
pub fn eval_star_k_div_t(
    star: &StarModel,
    m_star: f64,
    prescription: &str,
    tidal_reduction: f64,
    qratio: f64,
    separation: f64,
    period: f64,
) -> Result<f64, StarError> {
    // `binary/private/binary_tides.f90:409,413,429` reads `b% r`
    // (`Rsun * s% photosphere_r`) and cached `s% L_phot`.
    let phot = cached_photosphere_info(star)?;
    let r_phot_cm = RSUN * phot.r_rsun;
    let omega_surf = star.aux.surf_avg_rot.omega;
    eval_star_k_div_t_with_state(
        star,
        m_star,
        r_phot_cm,
        phot.l_lsun,
        omega_surf,
        prescription,
        tidal_reduction,
        qratio,
        separation,
        period,
    )
}

#[cfg(test)]
#[path = "../unit_tests/inline/system_tides.rs"]
pub(crate) mod tests;
