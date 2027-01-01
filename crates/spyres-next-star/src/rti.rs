// SPDX-License-Identifier: GPL-3.0-or-later
//! Rayleigh-Taylor instability (`RTI`) mixing and turbulence evolution
//! (`star/private/hydro_alpha_rti_eqns.f90`, `mix_info.f90:1958-2305,
//! 2398-2413`, `star_utils.f90:1328-1445`, `remove_shells.f90:268-365`).
//!
//! `alpha_RTI` is stored as a [`ZoneField`] named [`ALPHA_FIELD`] on
//! [`State::fields`] with [`RemapPolicy::Conserved`], and evolved in a
//! separate nonlinear Newton-Thomas tridiagonal solve (no 6th structure
//! unknown), since `do1_dalpha_RTI_dt_eqn` (`hydro_alpha_rti_eqns.f90:34`)
//! depends only on `alpha` with all other quantities held from the start of
//! the step.

use spyres_next_engine::state::{RemapPolicy, State, ZoneField};
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{FOUR_PI, M_SUN};
use crate::error::ToyError as StarError;

/// Name of the per-zone `alpha_RTI` field in [`State::fields`].
pub const ALPHA_FIELD: &str = "alpha_RTI";

/// Controls for Rayleigh-Taylor instability (`controls.defaults:3100-3153,
/// 8580-8603`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtiControls {
    /// `RTI_A` (`controls.defaults:8580`).
    pub a: f64,
    /// `RTI_B` (`controls.defaults:8581`).
    pub b: f64,
    /// `RTI_C` (`controls.defaults:8582`).
    pub c: f64,
    /// `RTI_D` (`controls.defaults:8583`).
    pub d: f64,
    /// `RTI_C_X0_frac` (`controls.defaults:8587`).
    pub c_x0_frac: f64,
    /// `RTI_C_X_factor` (`controls.defaults:8588`).
    pub c_x_factor: f64,
    /// `RTI_max_alpha` (`controls.defaults:8592`).
    pub max_alpha: f64,
    /// `RTI_min_dm_behind_shock_for_full_on` (`Msun`, `:8593`).
    pub min_dm_behind_shock_for_full_on: f64,
    /// `RTI_dm_for_center_eta_nondecreasing` (`Msun`, `:8594`).
    pub dm_for_center_eta_nondecreasing: f64,
    /// `RTI_energy_floor` (`erg g^-1`, `:8595`).
    pub energy_floor: f64,
    /// `RTI_D_mix_floor` (`cm^2 s^-1`, `:8596`).
    pub d_mix_floor: f64,
    /// `RTI_min_m_for_D_mix_floor` (`Msun`, `:8597`).
    pub min_m_for_d_mix_floor: f64,
    /// `RTI_log_max_boost` (`:8601`).
    pub log_max_boost: f64,
    /// `RTI_m_full_boost` (`Msun`, `:8602`).
    pub m_full_boost: f64,
    /// `RTI_m_no_boost` (`Msun`, `:8603`).
    pub m_no_boost: f64,
    /// `RTI_smooth_mass` (`Msun`, `:3100`).
    pub smooth_mass: f64,
    /// `RTI_smooth_iterations` (`:3101`).
    pub smooth_iterations: usize,
    /// `RTI_smooth_fraction` (`:3102`).
    pub smooth_fraction: f64,
    /// `alpha_RTI_diffusion_factor` (`:3122`).
    pub alpha_diffusion_factor: f64,
    /// `dudt_RTI_diffusion_factor` (`:3123`).
    pub dudt_diffusion_factor: f64,
    /// `dedt_RTI_diffusion_factor` (`:3124`).
    pub dedt_diffusion_factor: f64,
    /// `dlnddt_RTI_diffusion_factor` (`:3125`).
    pub dlnddt_diffusion_factor: f64,
    /// `composition_RTI_diffusion_factor` (`:3126`).
    pub composition_diffusion_factor: f64,
    /// `alpha_RTI_src_max_q` (`:3141`).
    pub alpha_src_max_q: f64,
    /// `alpha_RTI_src_min_q` (`:3142`).
    pub alpha_src_min_q: f64,
    /// `alpha_RTI_src_min_v_div_cs` (`:3153`).
    pub alpha_src_min_v_div_cs: f64,
}

impl Default for RtiControls {
    fn default() -> Self {
        Self {
            a: 1.0e-3,
            b: 2.5,
            c: 0.2,
            d: 3.0,
            c_x0_frac: 0.9,
            c_x_factor: 0.0,
            max_alpha: 0.5,
            min_dm_behind_shock_for_full_on: 0.0,
            dm_for_center_eta_nondecreasing: 0.02,
            energy_floor: 0.0,
            d_mix_floor: 0.0,
            min_m_for_d_mix_floor: 0.0,
            log_max_boost: 3.0,
            m_full_boost: 4.0,
            m_no_boost: 5.0,
            smooth_mass: 0.0,
            smooth_iterations: 0,
            smooth_fraction: 1.0,
            alpha_diffusion_factor: 1.0,
            dudt_diffusion_factor: 1.0,
            dedt_diffusion_factor: 1.0,
            dlnddt_diffusion_factor: 1.0,
            composition_diffusion_factor: 1.0,
            alpha_src_max_q: 1.0,
            alpha_src_min_q: 0.0,
            alpha_src_min_v_div_cs: 1.0,
        }
    }
}

impl RtiControls {
    /// Validates finite bounds before evolution.
    ///
    /// # Errors
    /// Returns [`StarError::Model`] on invalid parameters.
    pub fn validate(&self) -> Result<(), StarError> {
        if !(self.max_alpha.is_finite() && self.max_alpha > 0.0) {
            return Err(StarError::Model(format!(
                "RTI_max_alpha must be finite and > 0 (got {})",
                self.max_alpha
            )));
        }
        if !(self.m_no_boost.is_finite()
            && self.m_full_boost.is_finite()
            && self.m_no_boost >= self.m_full_boost)
        {
            return Err(StarError::Model(format!(
                "RTI_m_no_boost ({}) must be >= RTI_m_full_boost ({})",
                self.m_no_boost, self.m_full_boost
            )));
        }
        for (name, v) in [
            ("RTI_A", self.a),
            ("RTI_B", self.b),
            ("RTI_C", self.c),
            ("RTI_D", self.d),
            ("RTI_energy_floor", self.energy_floor),
            ("RTI_D_mix_floor", self.d_mix_floor),
            ("RTI_smooth_mass", self.smooth_mass),
            ("alpha_RTI_diffusion_factor", self.alpha_diffusion_factor),
            ("dudt_RTI_diffusion_factor", self.dudt_diffusion_factor),
            ("dedt_RTI_diffusion_factor", self.dedt_diffusion_factor),
            ("dlnddt_RTI_diffusion_factor", self.dlnddt_diffusion_factor),
            (
                "composition_RTI_diffusion_factor",
                self.composition_diffusion_factor,
            ),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(StarError::Model(format!(
                    "{name} must be finite and >= 0 (got {v})"
                )));
            }
        }
        #[allow(clippy::float_cmp)]
        if self.composition_diffusion_factor != 1.0 {
            return Err(StarError::Model(format!(
                "composition_RTI_diffusion_factor must be 1.0 (got {}); \
                 mass ramp (max_M_RTI_factors_full_on / \
                 min_M_RTI_factors_full_off) is not implemented",
                self.composition_diffusion_factor
            )));
        }
        Ok(())
    }
}

/// Reads `alpha_RTI` from `state.fields`, returning zeros if absent.
#[must_use]
pub fn load_alpha(state: &State) -> Vec<f64> {
    state
        .fields
        .iter()
        .find(|f| f.name == ALPHA_FIELD)
        .map_or_else(|| vec![0.0; state.n_zones()], |f| f.values.clone())
}

/// Stores `alpha_RTI` in `state.fields` with [`RemapPolicy::Conserved`].
pub fn store_alpha(state: &mut State, values: Vec<f64>) {
    if let Some(f) = state.fields.iter_mut().find(|f| f.name == ALPHA_FIELD) {
        f.values = values;
        f.policy = RemapPolicy::Conserved;
    } else {
        state.fields.push(ZoneField {
            name: ALPHA_FIELD,
            owner: "star-rti",
            policy: RemapPolicy::Conserved,
            values,
        });
    }
}

/// Shock location summary (`star_utils.f90:1328-1445`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShockInfo {
    /// Enclosed mass at the shock (`g`; `0` when absent).
    pub mass: f64,
    /// Relative mass coordinate `q` at the shock (`0` when absent).
    pub q: f64,
    /// Shock radius (`cm`; `0` when absent).
    pub radius: f64,
    /// 0-based zone index just outside the shock (`0` when absent).
    pub k: usize,
}

/// Finds the outermost shock where `|v| / cs` crosses `1`
/// (`star_utils.f90:1328-1404`), skipping single-point glitches.
#[must_use]
pub fn get_shock_info(
    state: &State,
    csound: &[f64],
    v_arr: &[f64],
) -> ShockInfo {
    let nz = state.n_zones();
    if nz < 3 || csound.len() != nz || v_arr.len() != nz {
        return ShockInfo::default();
    }
    let mut r_outer = Exact::exp(state.ln_r[0]);
    let mut v_div_cs_00 = v_arr[0] / csound[0];
    let mut found: Option<(usize, f64)> = None;
    for k in 1..nz - 1 {
        let r_k = Exact::exp(state.ln_r[k]);
        let v_div_cs_m1 = v_div_cs_00;
        v_div_cs_00 = v_arr[k] / csound[k];
        let v_max = v_div_cs_00.max(v_div_cs_m1);
        let v_min = v_div_cs_00.min(v_div_cs_m1);
        if v_max >= 1.0 && v_min < 1.0 && v_arr[k + 1] > csound[k + 1] {
            let f0 = v_div_cs_00 - 1.0;
            let f1 = v_div_cs_m1 - 1.0;
            let r_shock = r_k - f0 * (r_outer - r_k) / (f1 - f0);
            if r_shock.is_finite() && r_shock > 0.0 {
                found = Some((k - 1, r_shock));
                break;
            }
        }
        if v_min <= -1.0 && v_max > -1.0 && v_arr[k + 1] < -csound[k + 1] {
            let f0 = v_div_cs_00 + 1.0;
            let f1 = v_div_cs_m1 + 1.0;
            let r_shock = r_k - f0 * (r_outer - r_k) / (f1 - f0);
            if r_shock.is_finite() && r_shock > 0.0 {
                found = Some((k - 1, r_shock));
                break;
            }
        }
        r_outer = r_k;
    }
    let Some((k, r_shock)) = found else {
        return ShockInfo::default();
    };
    let xmstar: f64 = state.dm.iter().sum();
    let m_k: f64 = state.inner.m + state.dm[k..].iter().sum::<f64>();
    let r_k = Exact::exp(state.ln_r[k]);
    let r_in = if k + 1 < nz {
        Exact::exp(state.ln_r[k + 1])
    } else {
        state.inner.r
    };
    let frac = ((r_shock - r_in) / (r_k - r_in).max(1.0e-99)).clamp(0.0, 1.0);
    let m_shock = m_k - (1.0 - frac) * state.dm[k];
    let q_shock = if xmstar > 0.0 {
        ((m_shock - state.inner.m) / xmstar).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ShockInfo {
        mass: m_shock,
        q: q_shock,
        radius: r_shock,
        k,
    }
}

fn mass_above_center(state: &State) -> (Vec<f64>, Vec<f64>, f64) {
    let nz = state.n_zones();
    let mut m = vec![0.0; nz];
    let mut acc = state.inner.m;
    for k in (0..nz).rev() {
        acc += state.dm[k];
        m[k] = acc;
    }
    let xmstar = (acc - state.inner.m).max(1.0e-99);
    let q: Vec<f64> =
        m.iter().map(|&mk| (mk - state.inner.m) / xmstar).collect();
    (m, q, xmstar)
}

fn do_smoothing_by_mass(
    m: &[f64],
    dm: &[f64],
    smooth_mass_msun: f64,
    iterations: usize,
    val: &mut [f64],
) {
    let nz = val.len();
    if nz < 3 || smooth_mass_msun <= 0.0 || iterations == 0 {
        return;
    }
    let dm_half = 0.5 * smooth_mass_msun * M_SUN;
    let mut work = val.to_vec();
    for _ in 0..iterations {
        for kc in (1..nz - 1).rev() {
            let mmid = m[kc] - 0.5 * dm[kc];
            let mlo = mmid - dm_half;
            let mhi = mmid + dm_half;
            let mut k_inner = kc;
            let mut v = 0.0;
            let mut mtotal = 0.0;
            for k in kc..nz {
                if m[k] - 0.5 * dm[k] <= mlo {
                    k_inner = k;
                    let take = m[k] - mlo;
                    v += val[k] * take;
                    mtotal += take;
                    break;
                }
            }
            let mut k_outer = kc;
            for k in (0..=kc).rev() {
                if m[k] >= mhi {
                    k_outer = k;
                    let take = mhi - (m[k] - dm[k]);
                    v += val[k] * take;
                    mtotal += take;
                    break;
                }
            }
            for k in (k_outer + 1)..k_inner {
                v += val[k] * dm[k];
                mtotal += dm[k];
            }
            work[kc] = if mtotal > 0.0 { v / mtotal } else { 0.0 };
        }
        val[1..nz - 1].copy_from_slice(&work[1..nz - 1]);
    }
}

/// Computes `min(0, dP/dr * drho/dr)` per zone (`mix_info.f90:2135-2230`).
#[must_use]
pub fn dpdr_drhodr_info(
    state: &State,
    csound: &[f64],
    peos: &[f64],
    v_arr: &[f64],
    alpha_start: &[f64],
    ctl: &RtiControls,
) -> Vec<f64> {
    let nz = state.n_zones();
    if nz < 3 {
        return vec![0.0; nz];
    }
    let (m, _, _) = mass_above_center(state);
    let mut p_face = vec![0.0; nz];
    let mut rho_face = vec![0.0; nz];
    let rho: Vec<f64> = state.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    p_face[0] = peos[0];
    rho_face[0] = rho[0];
    for k in 1..nz {
        let alfa = state.dm[k - 1] / (state.dm[k - 1] + state.dm[k]);
        let beta = 1.0 - alfa;
        p_face[k] = alfa * peos[k] + beta * peos[k - 1];
        rho_face[k] = alfa * rho[k] + beta * rho[k - 1];
    }
    let mut dpdr = vec![0.0; nz];
    let mut drhodr = vec![0.0; nz];
    for k in 1..nz - 1 {
        if alpha_start[k] == 0.0
            && v_arr[k] / csound[k] < ctl.alpha_src_min_v_div_cs
        {
            continue;
        }
        let r_out = Exact::exp(state.ln_r[k]);
        let r_in = Exact::exp(state.ln_r[k + 1]);
        let rmid = 0.5 * (r_out + r_in);
        let dr = state.dm[k] / (FOUR_PI * rmid * rmid * rho[k]);
        if dr > 0.0 {
            dpdr[k] = (p_face[k] - p_face[k + 1]) / dr;
            drhodr[k] = (rho_face[k] - rho_face[k + 1]) / dr;
        }
    }
    if ctl.smooth_mass > 0.0 && ctl.smooth_iterations > 0 {
        do_smoothing_by_mass(
            &m,
            &state.dm,
            ctl.smooth_mass,
            ctl.smooth_iterations,
            &mut drhodr,
        );
        do_smoothing_by_mass(
            &m,
            &state.dm,
            ctl.smooth_mass,
            ctl.smooth_iterations,
            &mut dpdr,
        );
    } else if ctl.smooth_fraction < 1.0 {
        let c = ctl.smooth_fraction;
        let d = 0.5 * (1.0 - c);
        let mut p_copy = dpdr.clone();
        let mut r_copy = drhodr.clone();
        for k in 1..nz - 1 {
            p_copy[k] = c * dpdr[k] + d * (dpdr[k - 1] + dpdr[k + 1]);
            if !(drhodr[k - 1] == 0.0 && drhodr[k] == 0.0) {
                r_copy[k] = c * drhodr[k] + d * (drhodr[k - 1] + drhodr[k + 1]);
            }
        }
        p_copy[nz - 1] = c * dpdr[nz - 2] + 2.0 * d * dpdr[nz - 3];
        r_copy[nz - 1] = c * drhodr[nz - 2] + 2.0 * d * drhodr[nz - 3];
        dpdr = p_copy;
        drhodr = r_copy;
    }
    (0..nz).map(|k| (dpdr[k] * drhodr[k]).min(0.0)).collect()
}

/// RTI face diffusivities and mixing flows (`mix_info.f90:1958-2130`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RtiMixInfo {
    /// Face diffusivity `eta_RTI` (`cm^2 s^-1`), length `nz`.
    pub eta: Vec<f64>,
    /// Face mixing flow `sig_RTI` (`g s^-1`), length `nz`.
    pub sig: Vec<f64>,
    /// Shock position summary.
    pub shock: ShockInfo,
}

/// Computes `eta_RTI`, `sig_RTI`, and `ShockInfo` (`mix_info.f90:1958-2130`).
///
/// # Errors
/// Returns [`StarError::Model`] if `eta_RTI` becomes non-finite inside
/// `q <= alpha_RTI_src_max_q`.
#[allow(clippy::too_many_arguments)]
pub fn set_rti_mixing_info(
    state: &State,
    csound: &[f64],
    v_arr: &[f64],
    alpha: &[f64],
    h1_idx: Option<usize>,
    dt: f64,
    (mix_factor, sig_term_limit): (f64, f64),
    ctl: &RtiControls,
) -> Result<RtiMixInfo, StarError> {
    let nz = state.n_zones();
    let mut eta = vec![0.0; nz];
    let mut sig = vec![0.0; nz];
    let shock = get_shock_info(state, csound, v_arr);
    if ctl.c <= 0.0 || nz < 2 {
        return Ok(RtiMixInfo { eta, sig, shock });
    }
    let (m, q, _) = mass_above_center(state);
    let rho: Vec<f64> = state.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    let surf_h1 = h1_idx.map_or(0.0, |j| state.x.get(j, 0));

    let mut shock_mass_start = 1.0e99;
    for k in 0..nz {
        if v_arr[k] > csound[k] {
            if k > 0 {
                shock_mass_start = m[k];
            }
            break;
        }
    }
    let min_dm = ctl.min_dm_behind_shock_for_full_on * M_SUN;
    let max_boost = Exact::exp10(ctl.log_max_boost);
    let m_full = ctl.m_full_boost * M_SUN;
    let m_no = ctl.m_no_boost * M_SUN;
    let dm_center = ctl.dm_for_center_eta_nondecreasing * M_SUN;
    let mut min_eta = -1.0;

    for k in 0..nz {
        let x_k = h1_idx.map_or(0.0, |j| state.x.get(j, k));
        let f = (x_k - ctl.c_x0_frac * surf_h1).max(0.0);
        let mut c = ctl.c * (1.0 + f * f * ctl.c_x_factor);
        if m[k] < m_no {
            if m[k] <= m_full {
                c *= max_boost;
            } else {
                let alfa = (m_no - m[k]) / (m_no - m_full);
                c *= Exact::exp10(alfa * ctl.log_max_boost);
            }
        }
        if min_dm > 0.0 && shock_mass_start - m[k] < min_dm {
            c *= (shock_mass_start - m[k]) / min_dm;
        }
        if k > 0 {
            let alpha_face = (state.dm[k - 1] * alpha[k]
                + state.dm[k] * alpha[k - 1])
                / (state.dm[k - 1] + state.dm[k]);
            let alfa_f = state.dm[k - 1] / (state.dm[k - 1] + state.dm[k]);
            let cs_face = alfa_f * csound[k] + (1.0 - alfa_f) * csound[k - 1];
            eta[k] = c * alpha_face * cs_face * r[k];
            if !eta[k].is_finite() && q[k] <= ctl.alpha_src_max_q {
                return Err(StarError::Model(format!(
                    "set_rti_mixing_info: non-finite eta_RTI at zone {k}"
                )));
            }
            if m[k] - state.inner.m <= dm_center {
                if min_eta < 0.0 {
                    min_eta = eta[k];
                } else if min_eta > eta[k] {
                    eta[k] = min_eta;
                }
            }
        }
    }

    let mut max_sig = 0.0_f64;
    for k in 1..nz {
        let d_k = eta[k];
        if d_k <= 0.0 || (shock.q > 0.0 && q[k] > shock.q) {
            continue;
        }
        let alfa_f = state.dm[k - 1] / (state.dm[k - 1] + state.dm[k]);
        let rho_face = alfa_f * rho[k] + (1.0 - alfa_f) * rho[k - 1];
        let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
        let f1 = FOUR_PI * r[k] * r[k] * rho_face;
        let s_k = (mix_factor * d_k * f1 * f1) / dm_bar;
        if !s_k.is_finite() {
            sig[k] = 1.0e99;
        } else {
            sig[k] = s_k;
        }
        if sig[k] > max_sig {
            max_sig = sig[k];
        }
    }
    if max_sig >= 1.0 && dt > 0.0 {
        for k in 1..nz {
            if sig[k] == 0.0 {
                continue;
            }
            let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
            let siglim = sig_term_limit * dm_bar / dt;
            if sig[k] > siglim {
                sig[k] = siglim;
            }
        }
    }
    Ok(RtiMixInfo { eta, sig, shock })
}

/// Composition-mixing diffusivity contribution from RTI (`mix_info.f90:2398-2413`).
#[must_use]
pub fn d_rti_for_mix(m_k: f64, eta_k: f64, ctl: &RtiControls) -> f64 {
    let min_m = ctl.min_m_for_d_mix_floor * M_SUN;
    let d = if eta_k < ctl.d_mix_floor && m_k >= min_m {
        ctl.d_mix_floor
    } else {
        eta_k
    };
    ctl.composition_diffusion_factor * d.max(0.0)
}

/// Solves a tridiagonal system `a[k] x[k-1] + b[k] x[k] + c[k] x[k+1] = rhs[k]`
/// using Thomas elimination.
fn thomas(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, StarError> {
    let n = rhs.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    if !b[0].is_finite() || b[0] == 0.0 {
        return Err(StarError::Model(
            "rti tridiagonal: zero pivot at 0".into(),
        ));
    }
    cp[0] = c[0] / b[0];
    dp[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        if !denom.is_finite() || denom == 0.0 {
            return Err(StarError::Model(format!(
                "rti tridiagonal: zero pivot at {i}"
            )));
        }
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Ok(x)
}

/// Evolves `alpha_RTI` across one step of `dt` (s) using a separate nonlinear
/// Newton-Thomas tridiagonal solve (`hydro_alpha_rti_eqns.f90:34-160`).
///
/// Iterates to convergence because the sink `RTI_D * max(1, alpha/max) * alpha`
/// is quadratic above `RTI_max_alpha`. Keeps `alpha >= 0` by backtracking.
///
/// # Errors
/// Returns [`StarError::Model`] on invalid `dt`, singular matrix, or failure
/// to converge within 50 Newton iterations.
#[allow(clippy::too_many_arguments)]
pub fn solve_alpha_rti(
    state: &State,
    csound_start: &[f64],
    dpdr_drhodr: &[f64],
    sig_rti: &[f64],
    alpha_start: &[f64],
    dt: f64,
    ctl: &RtiControls,
) -> Result<Vec<f64>, StarError> {
    const MAX_ITERS: usize = 50;
    const RES_TOL: f64 = 1.0e-12;
    let nz = state.n_zones();
    if nz == 0 {
        return Ok(Vec::new());
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(StarError::Model(format!(
            "solve_alpha_rti: invalid dt = {dt}"
        )));
    }
    let (_, q, _) = mass_above_center(state);
    let rho: Vec<f64> = state.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    let fac = ctl.alpha_diffusion_factor;
    let inv_dt = 1.0 / dt;

    let mut alpha: Vec<f64> = alpha_start.iter().map(|&a| a.max(0.0)).collect();
    let mut sub = vec![0.0; nz];
    let mut diag = vec![0.0; nz];
    let mut sup = vec![0.0; nz];
    let mut rhs = vec![0.0; nz];

    let eval_res_and_jac = |a_vec: &[f64],
                            sub: &mut [f64],
                            diag: &mut [f64],
                            sup: &mut [f64],
                            rhs: &mut [f64]|
     -> f64 {
        let mut max_rel = 0.0_f64;
        for k in 0..nz {
            let dm = state.dm[k];
            let sig00 = if k > 0 { fac * sig_rti[k] } else { 0.0 };
            let sigp1 = if k + 1 < nz {
                fac * sig_rti[k + 1]
            } else {
                0.0
            };
            let a0 = a_vec[k];
            let am1 = if k > 0 { a_vec[k - 1] } else { 0.0 };
            let ap1 = if k + 1 < nz { a_vec[k + 1] } else { 0.0 };
            let flux00 = if k > 0 { -sig00 * (am1 - a0) } else { 0.0 };
            let fluxp1 = if k + 1 < nz { -sigp1 * (a0 - ap1) } else { 0.0 };
            let dadt_mix = (fluxp1 - flux00) / dm;
            let dm_dadt_mix_m1 = sig00 / dm;
            let dm_dadt_mix_p1 = sigp1 / dm;
            let dm_dadt_mix_00 = -(sig00 + sigp1) / dm;

            let (sink, dsink_da) = if a0 <= 0.0 || ctl.d <= 0.0 {
                (0.0, 0.0)
            } else {
                let rmid = if k + 1 < nz {
                    0.5 * (r[k] + r[k + 1])
                } else {
                    0.5 * (r[k] + state.inner.r)
                };
                let cs_rmid = csound_start[k] / rmid;
                if a0 > ctl.max_alpha {
                    let k_q = ctl.d / ctl.max_alpha * cs_rmid;
                    (k_q * a0 * a0, 2.0 * k_q * a0)
                } else {
                    let k_l = ctl.d * cs_rmid;
                    (k_l * a0, k_l)
                }
            };

            let inst2 = -dpdr_drhodr[k];
            let (src, dsrc_da) = if inst2 <= 0.0
                || q[k] > ctl.alpha_src_max_q
                || q[k] < ctl.alpha_src_min_q
                || alpha_start[k] >= ctl.max_alpha
            {
                (0.0, 0.0)
            } else {
                let inv_rho = inst2.sqrt() / rho[k];
                ((ctl.a + ctl.b * a0) * inv_rho, ctl.b * inv_rho)
            };

            let dadt_exp = dadt_mix + (src - sink);
            let dadt_act = (a0 - alpha_start[k]) * inv_dt;
            let res = dadt_exp - dadt_act;
            let scale = (1.0_f64).max(a0.max(alpha_start[k]) * inv_dt);
            max_rel = max_rel.max((res / scale).abs());

            // Solve J * da = -res
            sub[k] = dm_dadt_mix_m1;
            sup[k] = dm_dadt_mix_p1;
            diag[k] = dm_dadt_mix_00 + dsrc_da - dsink_da - inv_dt;
            rhs[k] = -res;
        }
        max_rel
    };

    let mut trial = vec![0.0; nz];
    for _iter in 0..MAX_ITERS {
        let err =
            eval_res_and_jac(&alpha, &mut sub, &mut diag, &mut sup, &mut rhs);
        if err <= RES_TOL {
            return Ok(alpha);
        }
        let da = thomas(&sub, &diag, &sup, &rhs)?;
        // Backtrack to preserve alpha >= 0 and reduce residual norm.
        let mut step = 1.0_f64;
        for k in 0..nz {
            if alpha[k] + da[k] < 0.0 && da[k] < 0.0 {
                let lim = -alpha[k] / da[k];
                step = step.min(lim);
            }
        }
        let mut accepted = false;
        let mut s_try = step.clamp(0.0, 1.0);
        for _ in 0..20 {
            for k in 0..nz {
                trial[k] = (alpha[k] + s_try * da[k]).max(0.0);
            }
            let err_try = eval_res_and_jac(
                &trial,
                &mut vec![0.0; nz],
                &mut vec![0.0; nz],
                &mut vec![0.0; nz],
                &mut vec![0.0; nz],
            );
            if err_try.is_finite() && (err_try < err || err_try <= RES_TOL) {
                alpha.copy_from_slice(&trial);
                accepted = true;
                break;
            }
            s_try *= 0.5;
        }
        if !accepted {
            // Take the non-negative full step if damping stalled near zero.
            for k in 0..nz {
                alpha[k] = (alpha[k] + step * da[k]).max(0.0);
            }
        }
    }
    let final_err =
        eval_res_and_jac(&alpha, &mut sub, &mut diag, &mut sup, &mut rhs);
    if final_err <= RES_TOL {
        return Ok(alpha);
    }
    Err(StarError::Model(format!(
        "solve_alpha_rti: did not converge in {MAX_ITERS} iterations \
         (max_rel_res={final_err:e})"
    )))
}

/// Finds the fallback inner cut index `k0` (removing zones `k0..nz`) matching
/// MESA `do_remove_fallback` (`star/private/remove_shells.f90:268-365`).
///
/// Returns `None` when no fallback region is found (or when no velocities exist).
#[must_use]
pub fn fallback_cut_zone(
    state: &State,
    energy: &[f64],
    csound: &[f64],
    cgrav: &[f64],
    check_total_energy: bool,
    speed_limit: f64,
) -> Option<usize> {
    let nz = state.n_zones();
    if nz < 2 || energy.len() != nz || csound.len() != nz {
        return None;
    }
    let v = state.u.as_deref().or(state.vel.as_deref())?;
    let (m, _, _) = mass_above_center(state);
    let r: Vec<f64> = state.ln_r.iter().map(|&x| Exact::exp(x)).collect();
    if check_total_energy {
        let mut sum_e = 0.0;
        let mut k0 = nz - 1;
        for k in (0..nz).rev() {
            let r_l = if k + 1 == nz { state.inner.r } else { r[k + 1] };
            let r_c = 0.5 * (r[k] + r_l);
            let m_c = m[k] - 0.5 * state.dm[k];
            let g_k = crate::cgrav::at(cgrav, k);
            let e_k = energy[k] * state.dm[k] + 0.5 * v[k] * v[k] * state.dm[k]
                - g_k * m_c * state.dm[k] / r_c;
            sum_e += e_k;
            if sum_e < 0.0 {
                k0 = k;
                break;
            }
            k0 = k;
        }
        if sum_e >= 0.0 {
            return None;
        }
        for k in (0..k0).rev() {
            let r_l = r[k + 1];
            let r_c = 0.5 * (r[k] + r_l);
            let m_c = m[k] - 0.5 * state.dm[k];
            let g_k = crate::cgrav::at(cgrav, k);
            let e_k = energy[k] * state.dm[k] + 0.5 * v[k] * v[k] * state.dm[k]
                - g_k * m_c * state.dm[k] / r_c;
            if e_k > 0.0 {
                k0 = k + 1;
                break;
            }
        }
        (k0 > 0 && k0 < nz).then_some(k0)
    } else {
        if -v[nz - 1] <= speed_limit * csound[nz - 1] {
            return None;
        }
        let mut k0 = nz - 1;
        for k in (0..nz - 1).rev() {
            k0 = k + 1;
            if -v[k] < speed_limit * csound[k] {
                break;
            }
        }
        (k0 > 0 && k0 < nz).then_some(k0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor};

    fn make_state(nz: usize, u: Vec<f64>) -> State {
        State {
            dm: vec![1.0e32; nz],
            ln_rho: vec![0.0; nz],
            ln_t: vec![16.0; nz],
            ln_r: (0..nz)
                .map(|k| Exact::ln(1.0e10 - (k as f64) * 1.0e9))
                .collect(),
            lum: vec![0.0; nz],
            vel: None,
            u: Some(u),
            j_rot: None,
            x: SpeciesMajor::zeros(2, nz),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: InnerBoundary {
                m: 1.0e33,
                r: 1.0e9,
                l: 0.0,
            },
            fields: Vec::new(),
        }
    }

    #[test]
    fn solve_alpha_rti_converges_nonlinearly_above_max_alpha() {
        let nz = 3;
        let st = make_state(nz, vec![0.0; nz]);
        let cs = vec![1.0e8; nz];
        let dpdr_drhodr = vec![0.0; nz];
        let sig = vec![0.0; nz];
        let ctl = RtiControls {
            d: 3.0,
            max_alpha: 0.5,
            ..RtiControls::default()
        };
        // Start well above max_alpha so sink is quadratic: RTI_D * a^2 / max * cs / rmid.
        let a0 = vec![2.0; nz];
        let dt = 10.0;
        let out = solve_alpha_rti(&st, &cs, &dpdr_drhodr, &sig, &a0, dt, &ctl)
            .expect("nonlinear Newton-Thomas converges");
        for k in 0..nz {
            let r_k = Exact::exp(st.ln_r[k]);
            let r_in = if k + 1 < nz {
                Exact::exp(st.ln_r[k + 1])
            } else {
                st.inner.r
            };
            let rmid = 0.5 * (r_k + r_in);
            let k_q = ctl.d / ctl.max_alpha * cs[k] / rmid;
            // Exact backward-Euler root of a + dt * k_q * a^2 = a0.
            let exact = (-1.0 + (1.0 + 4.0 * dt * k_q * a0[k]).sqrt())
                / (2.0 * dt * k_q);
            assert!(out[k] >= 0.0);
            assert!(
                ((out[k] - exact) / exact).abs() < 1.0e-12,
                "k={k} got={} exact={exact}",
                out[k]
            );
        }
    }

    #[test]
    fn fallback_cut_zone_finds_bound_inner_region_and_speed_limit_cut() {
        let st = make_state(4, vec![5.0e8, 5.0e8, -5.0e7, -5.0e7]);
        let cs = vec![1.0e8; 4];
        let energy = vec![1.0e17, 1.0e17, 1.0e14, 1.0e14];
        let k_e =
            fallback_cut_zone(&st, &energy, &cs, &[], true, 0.1).expect("cut");
        assert_eq!(k_e, 2);
        let k_v =
            fallback_cut_zone(&st, &energy, &cs, &[], false, 0.1).expect("cut");
        assert_eq!(k_v, 2);
    }

    #[test]
    fn rti_validate_refuses_composition_diffusion_factor_not_one() {
        let ok = RtiControls::default();
        assert!(ok.validate().is_ok());
        let bad = RtiControls {
            composition_diffusion_factor: 2.0,
            ..RtiControls::default()
        };
        let err = bad
            .validate()
            .expect_err("non-unit composition_RTI_diffusion_factor must fail")
            .to_string();
        assert!(err.contains("composition_RTI_diffusion_factor"), "{err}");
    }

    #[test]
    fn get_shock_info_detects_outward_shock_crossing() {
        let st = make_state(5, vec![0.0, 0.5e8, 1.5e8, 2.0e8, 0.5e8]);
        let cs = vec![1.0e8; 5];
        let info = get_shock_info(&st, &cs, st.u.as_deref().unwrap());
        assert!(info.radius > 0.0);
        assert!(info.q > 0.0 && info.q < 1.0);
    }
}
