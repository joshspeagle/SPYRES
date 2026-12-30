// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate GYRE schema-120 pulsation model export and `spyres-next-gyre`
//! wrapper (`astero/private/gyre_support.f90`,
//! `star/private/pulse_gyre.f90`).

use std::path::Path;

use spyres_astero::inlist::controls::AsteroSearchControls;
use spyres_astero::pulse::gyre_support::{
    store_new_oscillation_results, OscResult,
};
use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, State};
use spyres_next_gyre::mesa::GyreMesa;
use spyres_next_gyre::mode::Mode;
use spyres_next_gyre::GyreError;
use spyres_next_num::Real;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::G;
use spyres_next_star::mixing::face_profile_with;
use spyres_next_star::mlt::{Convection, MixClass};
use spyres_next_star::physics::face_masses;

/// In-memory GYRE schema-120 model payload in GYRE order (centre to surface).
#[derive(Debug, Clone, PartialEq)]
pub struct GyreModel120 {
    /// `[M_grav_surf (g), R_phot (cm), L_surf (erg/s)]`.
    pub global_data: [f64; 3],
    /// `point_data[j][c]` for schema 120 (`n_cols = 19`), centre first:
    /// `[r, m_grav, L, P, T, rho, gradT, brunt_N2, gamma1, grada,
    ///   chiT/chiRho, kap, dkap_dlnT, dkap_dlnd, eps_nuc, deps_dlnT,
    ///   deps_dlnd, eps_grav, omega_rot]`.
    pub point_data: Vec<Vec<f64>>,
    /// GYRE schema version (`120`).
    pub version: i32,
}

/// Piecewise-monotone cubic slopes matching MESA's `mk_pmcub4`
/// (`interp_1d/private/interp_1d_pm.f90:149-231`).
fn pm_slopes(x: &[f64; 4], f: &[f64; 4]) -> [f64; 4] {
    let mut h = [0.0; 3];
    let mut s = [0.0; 3];
    for j in 0..3 {
        h[j] = x[j + 1] - x[j];
        s[j] = (f[j + 1] - f[j]) / h[j];
    }
    let mut d = [0.0; 4];
    for j in 1..3 {
        if s[j - 1] * s[j] > 0.0 {
            let w1 = 2.0 * h[j] + h[j - 1];
            let w2 = h[j] + 2.0 * h[j - 1];
            d[j] = (w1 + w2) / (w1 / s[j - 1] + w2 / s[j]);
        }
    }
    d[0] = ((2.0 * h[0] + h[1]) * s[0] - h[0] * s[1]) / (h[0] + h[1]);
    if d[0] * s[0] <= 0.0 {
        d[0] = 0.0;
    } else if s[0] * s[1] <= 0.0 && d[0].abs() > 3.0 * s[0].abs() {
        d[0] = 3.0 * s[0];
    }
    d[3] = ((2.0 * h[2] + h[1]) * s[2] - h[2] * s[1]) / (h[2] + h[1]);
    if d[3] * s[2] <= 0.0 {
        d[3] = 0.0;
    } else if s[1] * s[2] <= 0.0 && d[3].abs() > 3.0 * s[2].abs() {
        d[3] = 3.0 * s[2];
    }
    d
}

fn pm_value(x: &[f64; 4], f: &[f64; 4], at: f64) -> f64 {
    let d = pm_slopes(x, f);
    let mut j = 0;
    while j + 2 < x.len() && at >= x[j + 1] {
        j += 1;
    }
    let h = x[j + 1] - x[j];
    let s = (f[j + 1] - f[j]) / h;
    let c3 = (3.0 * s - 2.0 * d[j] - d[j + 1]) / h;
    let c4 = (d[j] + d[j + 1] - 2.0 * s) / (h * h);
    let dx = at - x[j];
    f[j] + dx * (d[j] + dx * (c3 + dx * c4))
}

/// MESA's `eval_face` (`star/private/pulse_utils.f90:126-170`) at 0-based
/// face `i` (`0 <= i < nz`, surface first).
fn eval_face(dq: &[f64], v: &[f64], i: usize) -> f64 {
    let nz = v.len();
    if nz == 1 {
        return v[0];
    }
    if i == 0 {
        return v[0];
    }
    if i == 1 {
        return v[0] + dq[0] * (v[1] - v[0]) / (dq[1] + dq[0]);
    }
    if i >= nz - 1 {
        let j = nz - 1;
        return v[j] - dq[j] * (v[j] - v[j - 1]) / (dq[j] + dq[j - 1]);
    }
    let w_before = 0.5 * (dq[i - 2] + dq[i - 1]);
    let w_here = 0.5 * (dq[i - 1] + dq[i]);
    let w_after = 0.5 * (dq[i] + dq[i + 1]);
    let at_face = 0.5 * dq[i - 2] + dq[i - 1];
    let x = [
        0.0,
        w_before,
        w_before + w_here,
        w_before + w_here + w_after,
    ];
    let f = [v[i - 2], v[i - 1], v[i], v[i + 1]];
    pm_value(&x, &f, at_face)
}

/// Builds a [`GyreModel120`] from explicit surface-first profile slices
/// (length `nz`), ordered centre-to-surface for `GyreMesa::set_model`.
///
/// # Errors
/// Returns an error string when any input slice length differs from `r_cm.len()`,
/// or when `nz < 2`.
#[allow(clippy::too_many_arguments)]
pub fn build_gyre_model_120(
    r_cm: &[f64],
    m_grav_g: &[f64],
    l_erg_s: &[f64],
    dq: &[f64],
    p_dyn: &[f64],
    t_k: &[f64],
    rho_cgs: &[f64],
    grad_t: &[f64],
    brunt_n2: &[f64],
    gamma1: &[f64],
    grada: &[f64],
    chi_t: &[f64],
    chi_rho: &[f64],
    kap: &[f64],
    dkap_dlnt: &[f64],
    dkap_dlnd: &[f64],
    eps_nuc: &[f64],
    deps_dlnt: &[f64],
    deps_dlnd: &[f64],
    eps_grav: &[f64],
    omega_rot: &[f64],
    r_phot_cm: f64,
    keep_surface_point: bool,
    add_center_point: bool,
) -> Result<GyreModel120, String> {
    let nz = r_cm.len();
    if nz < 2 {
        return Err(format!("GYRE model requires at least 2 zones, got {nz}"));
    }
    let check = |name: &str, len: usize| -> Result<(), String> {
        if len != nz {
            return Err(format!(
                "GYRE slice '{name}' has len {len}, expected {nz}"
            ));
        }
        Ok(())
    };
    check("m_grav_g", m_grav_g.len())?;
    check("l_erg_s", l_erg_s.len())?;
    check("dq", dq.len())?;
    check("p_dyn", p_dyn.len())?;
    check("t_k", t_k.len())?;
    check("rho_cgs", rho_cgs.len())?;
    check("grad_t", grad_t.len())?;
    check("brunt_n2", brunt_n2.len())?;
    check("gamma1", gamma1.len())?;
    check("grada", grada.len())?;
    check("chi_t", chi_t.len())?;
    check("chi_rho", chi_rho.len())?;
    check("kap", kap.len())?;
    check("dkap_dlnt", dkap_dlnt.len())?;
    check("dkap_dlnd", dkap_dlnd.len())?;
    check("eps_nuc", eps_nuc.len())?;
    check("deps_dlnt", deps_dlnt.len())?;
    check("deps_dlnd", deps_dlnd.len())?;
    check("eps_grav", eps_grav.len())?;
    check("omega_rot", omega_rot.len())?;

    let start_k = usize::from(!keep_surface_point);
    let mut point_data = Vec::with_capacity(nz + usize::from(add_center_point));

    if add_center_point {
        let j = nz - 1;
        let chi_r = chi_rho[j].max(1.0e-99);
        point_data.push(vec![
            0.0,
            0.0,
            0.0,
            p_dyn[j],
            t_k[j],
            rho_cgs[j],
            grad_t[j],
            0.0,
            gamma1[j],
            grada[j],
            chi_t[j] / chi_r,
            kap[j],
            dkap_dlnt[j],
            dkap_dlnd[j],
            eps_nuc[j],
            deps_dlnt[j],
            deps_dlnd[j],
            eps_grav[j],
            omega_rot[j],
        ]);
    }

    // Store interior faces in GYRE order (centre -> surface).
    for k in (start_k..nz).rev() {
        let ct = eval_face(dq, chi_t, k);
        let cr = eval_face(dq, chi_rho, k).max(1.0e-99);
        point_data.push(vec![
            r_cm[k],
            m_grav_g[k],
            l_erg_s[k],
            eval_face(dq, p_dyn, k),
            eval_face(dq, t_k, k),
            eval_face(dq, rho_cgs, k),
            grad_t[k],
            brunt_n2[k],
            eval_face(dq, gamma1, k),
            eval_face(dq, grada, k),
            ct / cr,
            eval_face(dq, kap, k),
            eval_face(dq, dkap_dlnt, k),
            eval_face(dq, dkap_dlnd, k),
            eval_face(dq, eps_nuc, k),
            eval_face(dq, deps_dlnt, k),
            eval_face(dq, deps_dlnd, k),
            eval_face(dq, eps_grav, k),
            omega_rot[k],
        ]);
    }

    Ok(GyreModel120 {
        global_data: [m_grav_g[0], r_phot_cm, l_erg_s[0]],
        point_data,
        version: 120,
    })
}

/// Builds a [`GyreModel120`] from a `spyres-next-engine` [`State`] and
/// [`Derived`] microphysics, with caller-supplied face `grad_t`, `brunt_n2`,
/// `eps_grav`, and `omega_rot` slices.
///
/// # Errors
/// Propagates length errors from [`build_gyre_model_120`].
#[allow(clippy::too_many_arguments)]
pub fn gyre_model_from_state(
    state: &State,
    derived: &Derived,
    eps_nuc: &[f64],
    deps_dlnt: &[f64],
    deps_dlnd: &[f64],
    grad_t: &[f64],
    brunt_n2: &[f64],
    eps_grav: &[f64],
    omega_rot: &[f64],
    r_phot_cm: f64,
    keep_surface_point: bool,
    add_center_point: bool,
) -> Result<GyreModel120, String> {
    let nz = state.n_zones();
    let r_cm: Vec<f64> = state.ln_r.iter().map(|v| Exact::exp(*v)).collect();
    let m_inner = state.inner.m;
    let m_grav_g: Vec<f64> = face_masses(&state.dm)
        .into_iter()
        .map(|m| m + m_inner)
        .collect();
    let p_dyn: Vec<f64> = derived
        .eos
        .ln_p
        .val
        .iter()
        .map(|v| Exact::exp(*v))
        .collect();
    let t_k: Vec<f64> = state.ln_t.iter().map(|v| Exact::exp(*v)).collect();
    let rho_cgs: Vec<f64> =
        state.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
    let dm_tot: f64 = state.dm.iter().sum::<f64>().max(1.0e-99);
    let dq: Vec<f64> = state.dm.iter().map(|d| d / dm_tot).collect();
    let omega = if omega_rot.is_empty() {
        vec![0.0; nz]
    } else {
        omega_rot.to_vec()
    };
    let egrav = if eps_grav.is_empty() {
        vec![0.0; nz]
    } else {
        eps_grav.to_vec()
    };
    build_gyre_model_120(
        &r_cm,
        &m_grav_g,
        &state.lum,
        &dq,
        &p_dyn,
        &t_k,
        &rho_cgs,
        grad_t,
        brunt_n2,
        &derived.eos.gamma1.val,
        &derived.eos.grad_ad.val,
        &derived.eos.chi_t.val,
        &derived.eos.chi_rho.val,
        &derived.kap.kap.val,
        &derived.kap.kap.d_ln_t,
        &derived.kap.kap.d_ln_rho,
        eps_nuc,
        deps_dlnt,
        deps_dlnd,
        &egrav,
        &omega,
        r_phot_cm,
        keep_surface_point,
        add_center_point,
    )
}

/// Thin wrapper over `spyres_next_gyre::mesa::GyreMesa` mirroring
/// `spyres_astero::pulse::gyre_support::AsteroGyre` without touching frozen
/// `spyres-star`.
#[derive(Debug, Clone)]
pub struct NextGyre {
    /// Underlying pure GYRE 8.1 solver state.
    pub gyre: GyreMesa,
}

impl NextGyre {
    /// Initializes GYRE from `case_dir / ctrl.gyre_input_file` and sets
    /// MESA's physical constants (`astero/private/gyre_support.f90:45-72`).
    ///
    /// # Errors
    /// Returns an error string on unreadable input file or GYRE init error.
    pub fn init(
        case_dir: &Path,
        ctrl: &AsteroSearchControls,
        mesa_dir: &str,
    ) -> Result<Self, String> {
        if !ctrl.oscillation_code.trim().eq_ignore_ascii_case("gyre") {
            return Err(format!(
                "NextGyre requires oscillation_code = 'gyre', got '{}'",
                ctrl.oscillation_code
            ));
        }
        let path = case_dir.join(ctrl.gyre_input_file.trim());
        let text = std::fs::read_to_string(&path).map_err(|e| {
            format!("failed reading GYRE input file '{}': {e}", path.display())
        })?;
        let mut gyre =
            GyreMesa::init(&text).map_err(|e| format!("GYRE: {e}"))?;
        for (name, value) in [
            ("G_GRAVITY", STANDARD_CGRAV),
            ("C_LIGHT", CLIGHT),
            ("A_RADIATION", CRAD),
            ("M_SUN", MSUN),
            ("R_SUN", RSUN),
            ("L_SUN", LSUN),
        ] {
            gyre.set_constant(name, value)
                .map_err(|e| format!("GYRE set_constant({name}): {e}"))?;
        }
        gyre.set_constant_str(
            "GYRE_DIR",
            &format!("{}/gyre/gyre", mesa_dir.trim_end()),
        )
        .map_err(|e| format!("GYRE set_constant_str(GYRE_DIR): {e}"))?;
        Ok(Self { gyre })
    }

    /// Loads a [`GyreModel120`] into the GYRE solver.
    ///
    /// # Errors
    /// Propagates GYRE model-construction errors.
    pub fn set_model(&mut self, model: &GyreModel120) -> Result<(), String> {
        self.gyre
            .set_model(&model.global_data, &model.point_data, model.version)
            .map_err(|e| format!("GYRE set_model: {e}"))
    }

    /// Extracts all oscillation modes for spherical degree `el` into
    /// `spyres_astero::pulse::gyre_support::OscResult`.
    ///
    /// # Errors
    /// Propagates GYRE search errors.
    pub fn get_modes(&mut self, el: i32) -> Result<Vec<OscResult>, String> {
        let mut out = Vec::new();
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            store_new_oscillation_results(
                &mut out,
                md.wave.md_p.l,
                md.n_pg,
                0,
                md.e_norm()?,
                md.freq("UHZ")?.re,
                md.freq("RAD_PER_SEC")?.im,
            );
            Ok(0)
        };
        self.gyre
            .get_modes(el, &mut cb)
            .map_err(|e| format!("GYRE get_modes(l={el}): {e}"))?;
        Ok(out)
    }
}

/// Computes face `brunt_N2` (`s^-2`, length `nz`, surface first) from MESA's
/// `do_brunt_N2` formula (`star/private/brunt.f90:125-177`):
///
/// `N^2(k) = brunt_n2_coeff * g(k)^2 * ((rho/P)*(chi_T/chi_rho))_face(k) * (B(k) - (grad_T(k) - grad_ad_face(k)))`
///
/// Surface face `k = 0` is `0.0`. Matches `scale_brunt_b_to_n2_slices`
/// face-weighting (`(x[k]*dm[k-1] + x[k-1]*dm[k]) / (dm[k-1] + dm[k])`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_brunt_n2_from_faces(
    dm: &[f64],
    m_inner: f64,
    r_cm: &[f64],
    rho_cgs: &[f64],
    p_dyn: &[f64],
    chi_t: &[f64],
    chi_rho: &[f64],
    grad_ad: &[f64],
    grad_t: &[f64],
    brunt_b: &[f64],
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
) -> Vec<f64> {
    let nz = dm.len();
    let mut out = vec![0.0_f64; nz];
    if nz < 2 {
        return out;
    }
    let m_faces = face_masses(dm);
    let cell_q: Vec<f64> = (0..nz)
        .map(|k| {
            (rho_cgs[k] / p_dyn[k].max(1.0e-99))
                * (chi_t[k] / chi_rho[k].max(1.0e-99))
        })
        .collect();
    for k in 1..nz {
        let dm_sum = dm[k - 1] + dm[k];
        if dm_sum <= 0.0 || !dm_sum.is_finite() {
            continue;
        }
        let q_face = (cell_q[k] * dm[k - 1] + cell_q[k - 1] * dm[k]) / dm_sum;
        let grada_face =
            (grad_ad[k] * dm[k - 1] + grad_ad[k - 1] * dm[k]) / dm_sum;
        let grad_t_sub_grada = grad_t[k] - grada_face;
        let b_k = if brunt_b[k].abs() < min_magnitude_brunt_b {
            0.0
        } else {
            brunt_b[k]
        };
        if grad_t[k] == 0.0 || !grad_t_sub_grada.is_finite() || !b_k.is_finite()
        {
            out[k] = 0.0;
            continue;
        }
        let r = r_cm[k].max(1.0e-99);
        let g = G * (m_inner + m_faces[k]) / (r * r);
        let f = g * g * q_face;
        if f.is_finite() {
            out[k] = brunt_n2_coefficient * f * (b_k - grad_t_sub_grada);
        }
    }
    out
}

/// Computes per-face `(grad_t, brunt_n2, mix_class)` from an evolved `State`
/// and evaluated `Derived` microphysics using
/// [`spyres_next_star::mixing::face_profile_with`] and
/// [`compute_brunt_n2_from_faces`].
#[must_use]
pub fn compute_grad_t_and_brunt_n2(
    state: &State,
    derived: &Derived,
    conv: Convection,
    brunt_b: &[f64],
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
) -> (Vec<f64>, Vec<f64>, Vec<MixClass>) {
    let nz = state.n_zones();
    let profile = face_profile_with::<Exact>(state, derived, conv, brunt_b);
    let mut grad_t = vec![0.0_f64; nz];
    let mut mix_class = vec![MixClass::None; nz];
    for (k, (_, face, mc)) in profile.iter().enumerate() {
        grad_t[k] = face.grad_t.val();
        mix_class[k] = *mc;
    }
    let r_cm: Vec<f64> = state.ln_r.iter().map(|v| Exact::exp(*v)).collect();
    let rho_cgs: Vec<f64> =
        state.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
    let p_dyn: Vec<f64> = derived
        .eos
        .ln_p
        .val
        .iter()
        .map(|v| Exact::exp(*v))
        .collect();
    let b_slice = if brunt_b.len() == nz {
        brunt_b.to_vec()
    } else {
        vec![0.0_f64; nz]
    };
    let brunt_n2 = compute_brunt_n2_from_faces(
        &state.dm,
        state.inner.m,
        &r_cm,
        &rho_cgs,
        &p_dyn,
        &derived.eos.chi_t.val,
        &derived.eos.chi_rho.val,
        &derived.eos.grad_ad.val,
        &grad_t,
        &b_slice,
        min_magnitude_brunt_b,
        brunt_n2_coefficient,
    );
    (grad_t, brunt_n2, mix_class)
}

/// Builds a [`GyreModel120`] from a live accepted star step, assembling
/// `grad_t`, `brunt_n2`, and `eps_nuc` derivatives cleanly.
///
/// # Errors
/// Returns an explicit error when `add_atmosphere` is `true` (not yet wired
/// into [`GyreModel120`]) or on slice-length mismatch.
#[allow(clippy::too_many_arguments)]
pub fn build_gyre_model_for_star(
    state: &State,
    derived: &Derived,
    net: &NetOut,
    conv: Convection,
    brunt_b: &[f64],
    r_phot_cm: f64,
    add_atmosphere: bool,
    keep_surface_point: bool,
    add_center_point: bool,
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
) -> Result<(GyreModel120, Vec<MixClass>), String> {
    if add_atmosphere {
        return Err(
            "add_atmosphere = .true. is not yet wired into GyreModel120; \
             set add_atmosphere = .false."
                .to_owned(),
        );
    }
    let (grad_t, brunt_n2, mix_class) = compute_grad_t_and_brunt_n2(
        state,
        derived,
        conv,
        brunt_b,
        min_magnitude_brunt_b,
        brunt_n2_coefficient,
    );
    let model = gyre_model_from_state(
        state,
        derived,
        &net.eps_nuc.val,
        &net.eps_nuc.d_ln_t,
        &net.eps_nuc.d_ln_rho,
        &grad_t,
        &brunt_n2,
        &[],
        &[],
        r_phot_cm,
        keep_surface_point,
        add_center_point,
    )?;
    Ok((model, mix_class))
}

impl NextGyre {
    /// Loads `model` once and extracts all modes for every degree `l` with
    /// `nl[l] > 0`.
    ///
    /// # Errors
    /// Propagates GYRE model-load or mode-search errors.
    pub fn freqs(
        &mut self,
        model: &GyreModel120,
        nl: [usize; 4],
    ) -> Result<[Vec<OscResult>; 4], String> {
        self.set_model(model)?;
        let mut out: [Vec<OscResult>; 4] = Default::default();
        for (l, &count) in nl.iter().enumerate() {
            if count > 0 {
                let el = i32::try_from(l)
                    .map_err(|_| format!("invalid degree l={l}"))?;
                out[l] = self.get_modes(el)?;
            }
        }
        Ok(out)
    }
}
