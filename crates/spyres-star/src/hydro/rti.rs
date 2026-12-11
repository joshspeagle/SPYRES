// SPDX-License-Identifier: GPL-3.0-or-later
//! Duffell (2016) Rayleigh-Taylor instability (`RTI`) turbulent diffusivity
//! profiles (`set_dpdr_drhodr_info`, `set_rti_mixing_info` in
//! `star/private/mix_info.f90:1960-2240`) and coupled $\alpha_{\mathrm{RTI}}$
//! transport-source-sink equation (`do1_dalpha_rti_dt_eqn` in
//! `star/private/hydro_alpha_rti_eqns.f90:33-193`).
//!
//! In upstream MESA, `dPdr_dRhodr_info`, `eta_RTI`, `sig_RTI`, and
//! `sigmid_RTI` are evaluated once at the start of each step (outside Newton
//! iterations), while `alpha_RTI[k]` is solved implicitly inside the coupled
//! block-tridiagonal Henyey system with exact 3-point `(k - 1, k, k + 1)`
//! Jacobian entries.

use spyres_autodiff::AutoDiffReal4VarOrder1;
use spyres_const::{FOUR_PI, M_SUN};

use crate::hydro::eqns::HenyeySystem;
use spyres_utils::is_bad;

use crate::controls::error_layout::StarError;
use crate::io::report::{csound_face_at, eval_shock_info};
use crate::state::model::StarModel;

/// Sentinel `reset_starting_vectors` stores in `dPdr_dRhodr_info(k)`
/// (`star/private/star_utils.f90:1578`), marking it unset for this step.
pub const DPDR_DRHODR_INFO_UNSET: f64 = -1.0e99;

/// Marks `dPdr_dRhodr_info` unset, as `reset_starting_vectors` does at the
/// start of each try of a step and in every `set_vars`
/// (`star/private/star_utils.f90:1578`; `evolve.f90:333`,
/// `hydro_vars.f90:80`).
pub fn reset_dpdr_drhodr_info(model: &mut StarModel) {
    let nz = model.nz;
    model.aux.dpdr_drhodr_info.clear();
    model
        .aux
        .dpdr_drhodr_info
        .resize(nz, DPDR_DRHODR_INFO_UNSET);
}

/// Evaluates the start-of-step Rayleigh-Taylor baroclinic instability indicator
/// $(\partial P / \partial r)(\partial \rho / \partial r) \le 0$ across all
/// cells `k = 0..nz-1` (`set_dPdr_dRhodr_info` in
/// `star/private/mix_info.f90:2129-2240`), once per step: a non-negative
/// `dPdr_dRhodr_info(1)` means it is already set (`:2140-2143`), until
/// [`reset_dpdr_drhodr_info`] marks it unset.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if the already-set
/// `dPdr_dRhodr_info(1)` is not finite (`mix_info.f90:2141`, a
/// `mesa_error` upstream).
pub fn set_dpdr_drhodr_info(model: &mut StarModel) -> Result<(), StarError> {
    // `if (.not. s% RTI_flag) return` (`mix_info.f90:2139`).
    if !model.controls.rti_flag {
        return Ok(());
    }
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if let Some(&info1) = model.aux.dpdr_drhodr_info.first() {
        if info1 >= 0.0 {
            if is_bad(info1) {
                return Err(StarError::InvalidInput(format!(
                    "mesa_error in set_dPdr_dRhodr_info: bad \
                     dPdr_dRhodr_info(1) = {info1} (star/private/mix_info.f90:2141)"
                )));
            }
            return Ok(());
        }
    }
    if model.aux.dpdr_drhodr_info.len() != nz {
        model
            .aux
            .dpdr_drhodr_info
            .resize(nz, DPDR_DRHODR_INFO_UNSET);
    }
    if nz < 2 {
        return Err(StarError::InvalidInput(format!(
            "set_dpdr_drhodr_info reads dPdr(2) with nz = {nz} \
             (star/private/mix_info.f90:2200-2213; undefined upstream, #169)"
        )));
    }

    let p_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.peos, k))
        .collect();
    let rho_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.rho, k))
        .collect();

    let min_mach = model.controls.alpha_rti_src_min_v_div_cs;
    let mut dpdr = vec![0.0_f64; nz];
    let mut drhodr = vec![0.0_f64; nz];
    for k in 1..(nz - 1) {
        let a_start = model.aux.alpha_rti_start[k];
        let vel_k = if model.controls.u_flag {
            model.u[k]
        } else if model.controls.v_flag {
            model.v[k]
        } else {
            0.0
        };
        // `alpha_RTI_start(k) == 0 .and. v/csound(k) < min` (`mix_info.f90:2167-2170`).
        if a_start == 0.0 && vel_k / model.csound[k] < min_mach {
            continue;
        }
        let r_in = model.r[k + 1];
        let rmid = 0.5 * (model.r[k] + r_in);
        let dr_k = model.dm[k] / (FOUR_PI * rmid * rmid * model.rho[k]);
        dpdr[k] = (p_face[k] - p_face[k + 1]) / dr_k;
        drhodr[k] = (rho_face[k] - rho_face[k + 1]) / dr_k;
    }

    // Smooth `dPdr` and `drhodr` (`mix_info.f90:2185-2216`).
    let c = &model.controls;
    if c.rti_smooth_mass > 0.0 && c.rti_smooth_iterations > 0 {
        let (smooth_mass, iterations) =
            (c.rti_smooth_mass, c.rti_smooth_iterations);
        do_smoothing_by_mass(model, smooth_mass, iterations, &mut drhodr);
        do_smoothing_by_mass(model, smooth_mass, iterations, &mut dpdr);
    } else if c.rti_smooth_fraction < 1.0 {
        let c = c.rti_smooth_fraction;
        let d = 0.5 * (1.0 - c);
        let mut am1 = 0.0_f64;
        let mut a00 = dpdr[0];
        let mut ap1 = dpdr[1];
        for k in 1..nz - 1 {
            am1 = a00;
            a00 = ap1;
            ap1 = dpdr[k + 1];
            dpdr[k] = c * a00 + d * (am1 + ap1);
        }
        dpdr[nz - 1] = c * a00 + 2.0 * d * am1;
        a00 = drhodr[0];
        ap1 = drhodr[1];
        for k in 1..nz - 1 {
            am1 = a00;
            a00 = ap1;
            ap1 = drhodr[k + 1];
            if am1 == 0.0 && a00 == 0.0 {
                continue;
            }
            drhodr[k] = c * a00 + d * (am1 + ap1);
        }
        drhodr[nz - 1] = c * a00 + 2.0 * d * am1;
    }

    // `s% dPdr_info(k) = dPdr(k)`, `s% dRhodr_info(k) = drhodr(k)`
    // (`mix_info.f90:2219-2223`).
    model.aux.dpdr_info.resize(nz, 0.0);
    model.aux.drhodr_info.resize(nz, 0.0);
    for k in 0..nz {
        model.aux.dpdr_info[k] = dpdr[k];
        model.aux.drhodr_info[k] = drhodr[k];
        model.aux.dpdr_drhodr_info[k] =
            spyres_autodiff::f_min_mesa(dpdr[k] * drhodr[k], 0.0);
    }
    Ok(())
}

/// Mass-window smoothing of `val` over `smooth_mass` solar masses, repeated
/// `number_iterations` times (`do_smoothing_by_mass` in
/// `star/private/mix_info.f90:2245-2305`).
///
/// Upstream's inner-edge search `do k=k_center, nz, -1` runs zero times
/// because `k_center < nz`, so `k_inner = k_center` and the window's inner
/// partial cell contributes nothing; this is transcribed as written.
fn do_smoothing_by_mass(
    model: &StarModel,
    smooth_mass: f64,
    number_iterations: i64,
    val: &mut [f64],
) {
    let nz = model.nz;
    let mut work = val.to_vec();
    let smooth_m = smooth_mass * M_SUN;
    let dm_half = 0.5 * smooth_m;
    for _ in 0..number_iterations {
        for k_center in (1..nz - 1).rev() {
            let mmid = model.m[k_center] - 0.5 * model.dm[k_center];
            let mhi = mmid + dm_half;
            let k_inner = k_center;
            let mut v = 0.0_f64;
            let mut mtotal = 0.0_f64;
            let mut k_outer = k_center;
            for k in (0..=k_center).rev() {
                if model.m[k] >= mhi {
                    k_outer = k;
                    let mass_from_cell = mhi - (model.m[k] - model.dm[k]);
                    v += val[k] * mass_from_cell;
                    mtotal += mass_from_cell;
                    break;
                }
            }
            for k in (k_outer + 1)..k_inner {
                v += val[k] * model.dm[k];
                mtotal += model.dm[k];
            }
            work[k_center] = if mtotal > 0.0 { v / mtotal } else { 0.0 };
        }
        val[1..nz - 1].copy_from_slice(&work[1..nz - 1]);
    }
}

/// Computes Lagrangian RTI mass-diffusion coefficients `sig` from kinematic
/// diffusivity `eta`, area-density factor `4*pi*r^2*rho`, and zone mass
/// spacing `dm_bar`, gating out cells ahead of the shock and capping at
/// `sig_term_limit * dm_bar / dt` when `max_sig >= 1` (`get_RTI_sigmas` in
/// `star/private/mix_info.f90:2079-2126`).
#[allow(clippy::too_many_arguments)]
fn get_rti_sigmas(
    sig: &mut [f64],
    eta: &[f64],
    rho: &[f64],
    r: &[f64],
    dm_bar: &[f64],
    q: &[f64],
    shock_q: f64,
    mix_factor: f64,
    sig_term_limit: f64,
    dt: f64,
    stop_for_bad_nums: bool,
) -> Result<(), StarError> {
    let nz = sig.len();
    if nz == 0 {
        return Ok(());
    }
    sig[0] = 0.0;
    let mut max_sig = 0.0_f64;
    for k in 1..nz {
        let d = eta[k];
        if d <= 0.0 || (q[k] > shock_q && shock_q > 0.0) {
            sig[k] = 0.0;
            continue;
        }
        let f1 = FOUR_PI * r[k] * r[k] * rho[k];
        let f = f1 * f1;
        let cdcterm = mix_factor * d * f;
        let mut sig_k = cdcterm / dm_bar[k];
        // `star/private/mix_info.f90:2107-2113`.
        if is_bad(sig_k) {
            if stop_for_bad_nums {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "get_RTI_sigmas",
                    format_args!("sig(k) {} {sig_k}", k + 1),
                ));
            }
            sig_k = 1.0e99;
        }
        sig[k] = sig_k;
        if sig_k > max_sig {
            max_sig = sig_k;
        }
    }

    if max_sig < 1.0 {
        return Ok(());
    }
    for k in 0..nz {
        if sig[k] == 0.0 {
            continue;
        }
        let siglim = sig_term_limit * dm_bar[k] / dt;
        if sig[k] > siglim {
            sig[k] = siglim;
        }
    }
    Ok(())
}

/// Evaluates start-of-step Duffell (2016) RTI kinematic diffusivity
/// $\eta_{\mathrm{RTI},k} = C \alpha_{\mathrm{RTI,face},k} c_{s,k} r_k$ and
/// Lagrangian mass-diffusion coefficients `sig_rti` and `sigmid_rti` without
/// mutating convective `d_mix` or `sig` (`set_RTI_mixing_info` in
/// `star/private/mix_info.f90:1960-2076`, `star/private/micro.f90:96-100`,
/// `star/private/star_utils.f90:1328-1403`).
pub fn set_rti_mixing_info(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if !model.controls.rti_flag {
        return Ok(());
    }
    for v in [
        &mut model.aux.eta_rti,
        &mut model.aux.etamid_rti,
        &mut model.aux.boost_for_eta_rti,
        &mut model.aux.sig_rti,
        &mut model.aux.sigmid_rti,
    ] {
        if v.len() != nz {
            v.resize(nz, 0.0);
        }
        v.fill(0.0);
    }
    if model.controls.rti_c <= 0.0 {
        return Ok(());
    }

    // `s% surface_h1` from the last `do_report` (`star/private/report.f90:260`).
    // Before the first report upstream reads an unset derived-type component
    // (undefined, #169); with `RTI_C_X_factor = 0` any finite value gives
    // `C = RTI_C` exactly, so only a nonzero factor needs the value.
    let surface_h1 = match model.aux.report_surface_h1 {
        Some(v) => Some(v),
        None if model.controls.rti_c_x_factor == 0.0 => None,
        None => {
            return Err(StarError::InvalidInput(String::from(
                "set_rti_mixing_info: RTI_C_X_factor /= 0 before the first \
                 do_report reads an unset s% surface_h1 \
                 (star/private/mix_info.f90:2010; undefined upstream, #169)",
            )));
        }
    };

    if !model.controls.u_flag && model.v.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "set_rti_mixing_info: v has {} entries for nz = {nz}",
            model.v.len()
        )));
    }
    // Mass of the first cell moving faster than sound, unless it is the
    // surface cell (`mix_info.f90:1986-1997`).
    let mut shock_mass_start = 1.0e99_f64;
    for k in 0..nz {
        let v = if model.controls.u_flag {
            model.u[k]
        } else {
            model.v[k]
        };
        if v > model.csound[k] {
            if k > 0 {
                shock_mass_start = model.m[k];
            }
            break;
        }
    }

    // Boost and window parameters (`mix_info.f90:1999-2006`).
    let min_dm = model.controls.rti_min_dm_behind_shock_for_full_on * M_SUN;
    let log_max_boost = model.controls.rti_log_max_boost;
    let max_boost = spyres_math::exp10(log_max_boost);
    let m_full_boost = model.controls.rti_m_full_boost * M_SUN;
    let m_no_boost = model.controls.rti_m_no_boost * M_SUN;
    let mut min_eta = -1.0_f64;
    let dm_for_center_eta_nondecreasing =
        M_SUN * model.controls.rti_dm_for_center_eta_nondecreasing;

    // Outside-in pass sets `eta_rti` and `etamid_rti` using current `alpha_rti`
    // and `csound_face_at` (`mix_info.f90:2008-2060`, `micro.f90:96-100`).
    for k in 0..nz {
        // `f = max(0d0, s% X(k) - s% RTI_C_X0_frac*s% surface_h1)` and
        // `C = s% RTI_C*(1d0 + f*f*s% RTI_C_X_factor)` (`mix_info.f90:2010-2011`;
        // `maxsd` with the difference as destination, `mix_info.o:0x5ae4`).
        let mut c = match surface_h1 {
            Some(h1) => {
                let f = spyres_autodiff::f_max_mesa(
                    model.xh_mass[k] - model.controls.rti_c_x0_frac * h1,
                    0.0,
                );
                model.controls.rti_c
                    * (1.0 + f * f * model.controls.rti_c_x_factor)
            }
            None => model.controls.rti_c,
        };
        let m_k = model.m[k];
        // Mass boost (`mix_info.f90:2013-2020`).
        if m_k < m_no_boost {
            if m_k <= m_full_boost {
                c *= max_boost;
            } else {
                let alfa = (m_no_boost - m_k) / (m_no_boost - m_full_boost);
                c *= spyres_math::exp10(alfa * log_max_boost);
            }
        }
        // Taper behind the shock (`mix_info.f90:2022-2023`).
        if shock_mass_start - m_k < min_dm {
            c = c * (shock_mass_start - m_k) / min_dm;
        }

        let a_k = model.aux.alpha_rti[k];
        if k > 0 {
            let a_m1 = model.aux.alpha_rti[k - 1];
            // `mix_info.f90:2026-2028`.
            let alpha_face = (model.dq[k - 1] * a_k + model.dq[k] * a_m1)
                / (model.dq[k - 1] + model.dq[k]);
            let cs = csound_face_at(model, k);
            let mut eta_k = c * alpha_face * cs * model.r[k];
            // `mix_info.f90:2033-2040`.
            if is_bad(eta_k) && model.q[k] <= model.controls.alpha_rti_src_max_q
            {
                return Err(StarError::MicrophysicsError(format!(
                    "set_rti_mixing_info: non-finite eta_RTI at face {k}: {eta_k}"
                )));
            }
            if m_k - model.m_center <= dm_for_center_eta_nondecreasing {
                if min_eta < 0.0 {
                    min_eta = eta_k;
                } else if min_eta > eta_k {
                    eta_k = min_eta;
                }
            }
            model.aux.eta_rti[k] = eta_k;
        }

        model.aux.etamid_rti[k] = spyres_autodiff::f_max_mesa(
            c * a_k * model.csound[k] * model.rmid[k],
            min_eta,
        );
        // `s% boost_for_eta_RTI(k) = C/s% RTI_C` (`mix_info.f90:2053`).
        model.aux.boost_for_eta_rti[k] = c / model.controls.rti_c;
        // `mix_info.f90:2055-2058`.
        if is_bad(model.aux.etamid_rti[k]) {
            return Err(StarError::MicrophysicsError(format!(
                "set_rti_mixing_info: non-finite etamid_RTI at cell {k}: {}",
                model.aux.etamid_rti[k]
            )));
        }
    }

    let shock_q = eval_shock_info(model).q;
    let rho_face: Vec<f64> = (0..nz)
        .map(|k| model.face_value_alfa_beta(&model.rho, k))
        .collect();

    get_rti_sigmas(
        &mut model.aux.sig_rti,
        &model.aux.eta_rti,
        &rho_face,
        &model.r,
        &model.dm_bar,
        &model.q,
        shock_q,
        model.controls.mix_factor,
        model.controls.sig_term_limit,
        model.dt,
        model.controls.stop_for_bad_nums,
    )?;

    if model.controls.v_flag {
        get_rti_sigmas(
            &mut model.aux.sigmid_rti,
            &model.aux.etamid_rti,
            &model.rho,
            &model.rmid,
            &model.dm,
            &model.q,
            shock_q,
            model.controls.mix_factor,
            model.controls.sig_term_limit,
            model.dt,
            model.controls.stop_for_bad_nums,
        )?;
    }
    Ok(())
}

/// Assembles the $\alpha_{\mathrm{RTI}}$ transport-source-sink residual of
/// cell `k` and its `(k - 1, k, k + 1)` Jacobian entries
/// (`do1_dalpha_RTI_dt_eqn` in `star/private/hydro_alpha_rti_eqns.f90:33-193`).
///
/// Transcribed on `auto_diff_real_4var_order1` ([`AutoDiffReal4VarOrder1`])
/// with slots `d1[0] = a_m1`, `d1[1] = a_00`, `d1[2] = a_p1`, as upstream's
/// `d1val1`, `d1val2`, `d1val3`, so every division by an `auto_diff` value
/// takes its value as `x*powm1(y)` and the partials come from the operators.
/// Stores `source_minus_alpha_RTI(k)` and `source_plus_alpha_RTI(k)` as
/// upstream does on every evaluation (`:146-147`).
///
/// Reads the start-of-step `rho_start`, `r_start`, `csound_start` and
/// `alpha_RTI_start`, the step's `sig_RTI` and `dPdr_dRhodr_info`, and
/// `dxh_alpha_RTI`, the accumulated solver correction to `alpha_RTI`. Their
/// lengths are checked once per evaluation by `check_start_of_step_arrays`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the layout has `i_alpha_RTI` but no
/// `i_dalpha_RTI_dt` (upstream allocates both together, `init.f90:566-574`).
pub fn do1_dalpha_rti_dt_eqn(
    model: &mut StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `i_alpha_RTI = s% i_alpha_RTI`, `i_dalpha_RTI_dt = s% i_dalpha_RTI_dt`
    // (`hydro_alpha_rti_eqns.f90:62-63`).
    let (Some(i_alpha_rti), Some(i_dalpha_rti_dt)) =
        (model.layout.i_alpha_rti, model.layout.i_dalpha_rti_dt)
    else {
        return Err(StarError::InvalidInput(String::from(
            "do1_dalpha_rti_dt_eqn: layout has no alpha_RTI variable or \
             dalpha_RTI_dt equation",
        )));
    };
    let nz = model.nz;
    let c = &model.controls;
    let aux = &model.aux;

    // Starting and fixed quantities (`:66-77`). `r00 = s% r_start(k)` is
    // read upstream and not used.
    let sig = &aux.sig_rti;
    let dm = model.dm[k];
    let rho = aux.rho_start[k];
    let fac = c.alpha_rti_diffusion_factor;

    let sig00 = fac * sig[k];
    let sigp1 = if k + 1 < nz { fac * sig[k + 1] } else { 0.0 };

    // `a_00 = s% alpha_RTI(k)`, `a_00%d1val2 = 1d0` (`:79-80`).
    let a_00 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k], 1);

    // Alphas and fluxes (`:82-102`). `flux00 = -sig00*da00` is
    // `-(sig00*da00)` in Fortran, where unary minus binds below `*`.
    let flux00 = if k > 0 {
        let a_m1 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k - 1], 0);
        let da00 = a_m1 - a_00;
        -(sig00 * da00)
    } else {
        AutoDiffReal4VarOrder1::zero()
    };
    let fluxp1 = if k + 1 < nz {
        let a_p1 = AutoDiffReal4VarOrder1::independent(aux.alpha_rti[k + 1], 2);
        let dap1 = a_00 - a_p1;
        -(sigp1 * dap1)
    } else {
        AutoDiffReal4VarOrder1::zero()
    };

    // Flux divergence (`:105`): `div_self_real`, `powm1(dm)*x`.
    let dadt_mix = (fluxp1 - flux00) / dm;

    // Sources and sinks (`:108-142`).
    let dpdr_drhodr = aux.dpdr_drhodr_info[k];

    let source_minus = if a_00 <= 0.0 || c.rti_d <= 0.0 {
        AutoDiffReal4VarOrder1::zero()
    } else {
        let cs = aux.csound_start[k];
        let rmid = if k + 1 < nz {
            0.5 * (aux.r_start[k] + aux.r_start[k + 1])
        } else {
            0.5 * (aux.r_start[k] + model.r_center)
        };
        // `RTI_D = s% RTI_D*max(1d0,a_00/s% RTI_max_alpha)` (`:121`):
        // `div_self_real` then `max_real_self`, whose value is
        // `Max(x%val, 1d0)` with partial `Heaviside(x%val - 1d0)`.
        let rti_d = c.rti_d * (a_00 / c.rti_max_alpha).max_scalar(1.0);
        rti_d * a_00 * cs / rmid
    };

    // `instability2 > 0` means Rayleigh-Taylor unstable (`:125`).
    let instability2 = -dpdr_drhodr;
    let source_plus = if instability2 <= 0.0
        || model.q[k] > c.alpha_rti_src_max_q
        || model.q[k] < c.alpha_rti_src_min_q
    {
        AutoDiffReal4VarOrder1::zero()
    } else {
        let rti_b = c.rti_b;
        let instability = instability2.sqrt();
        // Turn off the source when `alpha_RTI_start` reaches the maximum
        // (`:136-140`).
        let a_plus_b_div_rho = if aux.alpha_rti_start[k] < c.rti_max_alpha {
            (c.rti_a + rti_b * a_00) / rho
        } else {
            AutoDiffReal4VarOrder1::zero()
        };
        a_plus_b_div_rho * instability
    };

    let dadt_source = source_plus - source_minus;
    let dadt_expected = dadt_mix + dadt_source;

    // `dadt_actual = s% dxh_alpha_RTI(k)/s% dt` with `d1val2 = 1d0/s% dt`
    // (`:151-155`): real divisions, assigned to the `auto_diff` value.
    let dt = model.dt;
    let mut dadt_actual =
        AutoDiffReal4VarOrder1::constant(aux.dxh_alpha_rti[k] / dt);
    dadt_actual.d1[1] = 1.0 / dt;

    // `eqn_scale = max(1d0, s% x_scale(i_dalpha_RTI_dt,k)/s% dt)` (`:157`).
    let eqn_scale = spyres_autodiff::f_max_mesa(
        sys.x_scale[k * sys.nvar + i_dalpha_rti_dt] / dt,
        1.0,
    );
    let resid = (dadt_expected - dadt_actual) / eqn_scale;

    // `s% source_minus_alpha_RTI(k) = source_minus%val` and
    // `s% source_plus_alpha_RTI(k) = source_plus%val` (`:146-147`).
    model.aux.source_minus_alpha_rti[k] = source_minus.val;
    model.aux.source_plus_alpha_rti[k] = source_plus.val;

    // Unpack (`:161-164`): `em1`, `e00`, `ep1` (`star_utils.f90:3011-3160`),
    // where `em1` returns at `k == 1` and `ep1` at `k == nz`.
    sys.equ[k * sys.nvar + i_dalpha_rti_dt] = resid.val;
    if k > 0 {
        sys.add_partial(k, i_dalpha_rti_dt, k - 1, i_alpha_rti, resid.d1[0]);
    }
    sys.add_partial(k, i_dalpha_rti_dt, k, i_alpha_rti, resid.d1[1]);
    if k + 1 < nz {
        sys.add_partial(k, i_dalpha_rti_dt, k + 1, i_alpha_rti, resid.d1[2]);
    }
    Ok(())
}
