// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's surface averages of rotation (`set_surf_avg_rotation_info`,
//! `star/private/hydro_rotation.f90:588-739`; `#2225`, rotation slice S2
//! step 2): mass-weighted averages over the cells between optical depths
//! `surf_avg_tau_min` and `surf_avg_tau` below the surface, which the
//! rotational wind boost (`winds.f90:292, 438`), the uniform-rotation
//! relaxation (`relax.f90:1361`) and the `surf_avg_*` history columns read.

use spyres_next_num::MathPolicy;

use crate::consts::{A_RAD, FOUR_PI, LN10};

/// The window of the averages: `surf_avg_tau_min` and `surf_avg_tau`
/// (`controls.defaults`: 1 and 100).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfAvgWindow {
    /// `surf_avg_tau_min`.
    pub tau_min: f64,
    /// `surf_avg_tau`.
    pub tau_max: f64,
}

impl Default for SurfAvgWindow {
    fn default() -> Self {
        Self {
            tau_min: 1.0,
            tau_max: 100.0,
        }
    }
}

/// What the averages read, surface first: faces `k` (`r`, `m`, `omega`,
/// `j_rot`, `r_equatorial`) and cells `k` (`dm`, `t`, `ln_t`, `ln_rho`,
/// `opacity`, `rmid`), each of `nz` values.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceProfile<'a> {
    /// Face radius `r` (cm).
    pub r: &'a [f64],
    /// Mass inside the face, `M_center` included (`m_grav`, g).
    pub m: &'a [f64],
    /// Angular velocity `omega` (rad s^-1).
    pub omega: &'a [f64],
    /// Specific angular momentum `j_rot` (cm^2 s^-1).
    pub j_rot: &'a [f64],
    /// Equatorial radius `r_equatorial` of `eval_fp_ft` (cm).
    pub r_equatorial: &'a [f64],
    /// Cell mass `dm` (g).
    pub dm: &'a [f64],
    /// Cell temperature `T` (K).
    pub t: &'a [f64],
    /// `ln T` of the cell.
    pub ln_t: &'a [f64],
    /// `ln rho` of the cell (MESA's `lnd`).
    pub ln_rho: &'a [f64],
    /// Cell opacity (cm^2 g^-1).
    pub opacity: &'a [f64],
    /// Cell radius `rmid` (cm; `set_rmid`, `star_utils.f90:1024-1064`).
    pub rmid: &'a [f64],
    /// Gravitational constant (MESA's `cgrav`, the same at every face).
    pub cgrav: f64,
    /// Optical depth at the surface face, `tau_factor * tau_base`.
    pub tau_surface: f64,
}

/// MESA's `s% *_avg_surf` (`hydro_rotation.f90:660, 728-737`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SurfAvgRotation {
    /// `omega_avg_surf` (rad s^-1).
    pub omega: f64,
    /// `omega_crit_avg_surf` (rad s^-1).
    pub omega_crit: f64,
    /// `w_div_w_crit_avg_surf`.
    pub w_div_w_crit: f64,
    /// `j_rot_avg_surf` (cm^2 s^-1).
    pub j_rot: f64,
    /// `v_rot_avg_surf` (cm s^-1).
    pub v_rot: f64,
    /// `v_crit_avg_surf` (cm s^-1).
    pub v_crit: f64,
    /// `v_div_v_crit_avg_surf`.
    pub v_div_v_crit: f64,
    /// `Lrad_div_Ledd_avg_surf`.
    pub lrad_div_ledd: f64,
    /// `opacity_avg_surf` (cm^2 g^-1), the mass-weighted mean opacity.
    ///
    /// Departure from MESA (#181): MESA adds each cell's opacity twice
    /// (`:707, 722`), so its `opacity_avg_surf` (the `surf_avg_opacity`
    /// history column, `history.f90:2037`) is twice this value. Nothing
    /// else reads it; the Eddington ratio comes from the first loop.
    pub opacity: f64,
    /// `logT_avg_surf`.
    pub log_t: f64,
    /// `logRho_avg_surf`.
    pub log_rho: f64,
}

/// `set_surf_avg_rotation_info` with rotation on, after its
/// `set_rotation_info(s, .true.)` (`hydro_rotation.f90:617`), which sets
/// the `omega` and `r_equatorial` that `p` carries.
///
/// # Errors
///
/// Fewer than two cells or arrays of different lengths.
pub fn surf_avg_rotation<P: MathPolicy>(
    p: &SurfaceProfile<'_>,
    win: SurfAvgWindow,
) -> Result<SurfAvgRotation, String> {
    let nz = p.r.len();
    let lens = [
        p.m.len(),
        p.omega.len(),
        p.j_rot.len(),
        p.r_equatorial.len(),
        p.dm.len(),
        p.t.len(),
        p.ln_t.len(),
        p.ln_rho.len(),
        p.opacity.len(),
        p.rmid.len(),
    ];
    if nz < 2 || lens.iter().any(|&n| n != nz) {
        return Err(format!(
            "surface averages: {nz} faces with arrays of {lens:?} values"
        ));
    }
    let partial = |dm: f64, tau: f64, dtau: f64| -> f64 {
        // `:645-652, 693-699`.
        if tau < win.tau_max {
            if tau < win.tau_min {
                return dm * (tau + dtau - win.tau_min) / dtau;
            } else if tau + dtau > win.tau_max {
                return dm * (win.tau_max - tau) / dtau;
            }
        }
        dm
    };
    // `:623-660`, with `get_Lrad_div_Ledd` (`star_utils.f90:2118-2137`).
    let mut tau = p.tau_surface;
    let (mut dmsum, mut lsum) = (0.0_f64, 0.0_f64);
    for k in 0..nz - 1 {
        let (kap, rmid) = (p.opacity[k], p.rmid[k]);
        let dtau = p.dm[k] * kap / (FOUR_PI * rmid * rmid);
        if tau + dtau <= win.tau_min {
            tau += dtau;
            continue;
        }
        let dm = partial(p.dm[k], tau, dtau);
        dmsum += dm;
        lsum += dm * lrad_div_ledd(p, k);
        tau += dtau;
        if tau >= win.tau_max {
            break;
        }
    }
    let lrad = lsum / dmsum;
    let gamma = 1.0 - if lrad < 0.9999 { lrad } else { 0.9999 };
    // `:663-737`.
    let mut s = [0.0_f64; 10];
    let (j, om, omc, wwc, vr, vc, vvc, kp, lt, lr) =
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9);
    let (mut tau, mut dmsum) = (p.tau_surface, 0.0_f64);
    for k in 0..nz - 1 {
        let kap = p.opacity[k];
        let rmid = 0.5 * (p.r_equatorial[k] + p.r_equatorial[k + 1]);
        let dtau = p.dm[k] * kap / (FOUR_PI * rmid * rmid);
        if tau + dtau <= win.tau_min {
            tau += dtau;
            continue;
        }
        let dm = partial(p.dm[k], tau, dtau);
        dmsum += dm;
        let cgrav = 0.5 * (p.cgrav + p.cgrav);
        let mmid = 0.5 * (p.m[k] + p.m[k + 1]);
        let omega = 0.5 * (p.omega[k] + p.omega[k + 1]);
        let j_rot = 0.5 * (p.j_rot[k] + p.j_rot[k + 1]);
        s[kp] += dm * kap;
        s[j] += dm * j_rot;
        let omega_crit = P::sqrt(gamma * cgrav * mmid / (rmid * rmid * rmid));
        s[wwc] += dm * (omega / omega_crit).abs();
        let (v_rot, v_crit) = (omega * rmid, omega_crit * rmid);
        s[om] += dm * omega;
        s[omc] += dm * omega_crit;
        s[vr] += dm * v_rot;
        s[vc] += dm * v_crit;
        s[vvc] += dm * (v_rot / v_crit).abs();
        s[lt] += dm * p.ln_t[k] / LN10;
        s[lr] += dm * p.ln_rho[k] / LN10;
        // Departure from MESA (#181): each cell's opacity once; MESA adds
        // `dm*kap` a second time here (`:722`).
        tau += dtau;
        if tau >= win.tau_max {
            break;
        }
    }
    Ok(SurfAvgRotation {
        omega: s[om] / dmsum,
        omega_crit: s[omc] / dmsum,
        w_div_w_crit: s[wwc] / dmsum,
        j_rot: s[j] / dmsum,
        v_rot: s[vr] / dmsum,
        v_crit: s[vc] / dmsum,
        v_div_v_crit: s[vvc] / dmsum,
        lrad_div_ledd: lrad,
        opacity: s[kp] / dmsum,
        log_t: s[lt] / dmsum,
        log_rho: s[lr] / dmsum,
    })
}

/// `get_Lrad_div_Ledd(s, k)` (`star_utils.f90:2118-2137`) for 0-based
/// `k < nz - 1`: face `j = max(k, 1)`, with `dm_bar(j)` the mean of the
/// two cells around it (`set_dm_bar`; `j` is never the centre here).
fn lrad_div_ledd(p: &SurfaceProfile<'_>, k: usize) -> f64 {
    if p.cgrav <= 0.0 {
        return 0.0;
    }
    let j = if k == 0 { 1 } else { k };
    let del_m = 0.5 * (p.dm[j - 1] + p.dm[j]);
    let p4 = |x: f64| x * x * x * x;
    let del_t4 = p4(p.t[j - 1]) - p4(p.t[j]);
    let area = FOUR_PI * p.r[j] * p.r[j];
    -(area * area * A_RAD * (del_t4 / del_m) / 3.0)
        / (FOUR_PI * p.cgrav * p.m[j])
}
