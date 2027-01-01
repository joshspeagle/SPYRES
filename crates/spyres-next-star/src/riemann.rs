// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's cell-centred hydrodynamics (`u_flag`, `#2225`): the rows of one
//! zone that change when the cell velocity `u` is an unknown, each
//! transcribed from MESA `26.4.1` in its order of operations.
//!
//! - [`hllc_face`]: the face velocity and pressure from the HLLC Riemann
//!   problem between two cells, with the hydrostatic reconstruction of the
//!   cell pressures (`do1_uface_and_Pface`,
//!   `star/private/hydro_riemann.f90:317-457`).
//! - [`dudt_row`]: the cell momentum row (`do1_dudt_eqn`,
//!   `hydro_riemann.f90:72-286`).
//! - [`radius_row`]: the radius row `dr / r0 = u_face dt / r0`
//!   (`do1_radius_eqn`, `star/private/hydro_momentum.f90:545-600`).
//! - [`compression_bc`]: the outer boundary that replaces the momentum row
//!   of cell 0 (`set_compression_BC`, `star/private/hydro_eqns.f90:
//!   1084-1100`).
//! - [`dprad_dm_row`]: the temperature row in its `dPrad/dm` form
//!   (`do1_alt_dlnT_dm_eqn`, `star/private/hydro_temperature.f90:43-155`),
//!   which MESA's `u_flag` cases use.
//! - [`face_work`]: the work through a face, `A u_face P_face`
//!   (`eval1_work`, `eval1_A_times_v_face_ad`,
//!   `star/private/hydro_energy.f90:614-830`).
//!
//! Indices are 0-based from the surface: face `k` is the outer face of
//! cell `k`, MESA's face `k + 1`. All quantities are CGS.
//!
//! Not transcribed, and refused where they are set: velocity time
//! centring (`using_velocity_time_centering`), RTI diffusion, `RSP2`,
//! `v_drag`, TDC's `Uq` term (`TDC_alpha_M > 0`), turbulent, viscous and
//! extra pressures, rotation's gravity correction, mass corrections and
//! flux limiting in the `dPrad/dm` form.

use spyres_next_num::Real;

use crate::consts::{A_RAD, C_LIGHT, FOUR_PI};

/// One side of a face for [`hllc_face`]: the cell's velocity `u`
/// (cm s^-1), density `rho` (g cm^-3), total pressure `p` (dyn cm^-2),
/// first adiabatic exponent `gamma1` and mass `dm` (g).
#[derive(Debug, Clone, Copy)]
pub struct Side<R> {
    /// Cell velocity (cm s^-1).
    pub u: R,
    /// Density (g cm^-3).
    pub rho: R,
    /// Total pressure (dyn cm^-2), MESA's `calc_Ptot_ad_tw`.
    pub p: R,
    /// First adiabatic exponent.
    pub gamma1: R,
    /// Cell mass (g).
    pub dm: f64,
}

/// The HLLC wave speed's denominator vanished or is not a number at a
/// face: MESA returns `ierr = -1` and the step is retried
/// (`hydro_riemann.f90:404-414`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BadFace;

/// Face velocity `u_face` (cm s^-1) and pressure `P_face` (dyn cm^-2) at a
/// face between the cell below it, `inner` (MESA's left state, cell `k`),
/// and the cell above it, `outer` (the right state, cell `k - 1`), at
/// radius `r` (cm) with `g_m = G m_grav` (cm^3 s^-2) of the face
/// (`do1_uface_and_Pface`, `hydro_riemann.f90:342-428`).
///
/// Each cell's pressure is carried to the face along hydrostatic
/// equilibrium over half its mass, `P +/- (dm / 2) dP/dm`,
/// `dP/dm = -G m / (r^2 4 pi r^2)`; the wave speeds are
/// `S_l = min(u_L - cs_L, u_R - cs_R)` and `S_r = max(u_R + cs_R,
/// u_L + cs_L)` by value, `cs = sqrt(gamma1 P / rho)` from the cells'
/// own pressures; `u_face` is the contact speed `S_s` and `P_face` the
/// mean of the two star-state pressures.
///
/// # Errors
///
/// [`BadFace`] when the denominator of `S_s` is zero or not a number.
pub fn hllc_face<R: Real>(
    inner: Side<R>,
    outer: Side<R>,
    r: R,
    g_m: f64,
) -> Result<(R, R), BadFace> {
    hllc_face_g(inner, outer, r, R::cst(g_m))
}

/// [`hllc_face`] taking an AD-capable `g_m = cgrav * fp_rot * m_grav`
/// (`get_G`, `hydro_riemann.f90:305-315`) so live `fp_rot(ln r)` derivatives
/// under `w_div_wc_flag` propagate cleanly into `u_face` and `P_face`.
///
/// # Errors
///
/// [`BadFace`] when the denominator of `S_s` is zero or not a number.
pub fn hllc_face_g<R: Real>(
    inner: Side<R>,
    outer: Side<R>,
    r: R,
    g_m: R,
) -> Result<(R, R), BadFace> {
    let c = R::cst;
    let r2 = r * r;
    let area = c(FOUR_PI) * r2;
    let cs_l = (inner.gamma1 * inner.p / inner.rho).sqrt();
    let cs_r = (outer.gamma1 * outer.p / outer.rho).sqrt();
    let dpdm_grav = (c(0.0) - g_m) / (r2 * area);
    let p_l = inner.p + c(0.5 * inner.dm) * dpdm_grav;
    let p_r = outer.p + c(-0.5 * outer.dm) * dpdm_grav;
    let (u_l, u_r) = (inner.u, outer.u);
    let (rho_l, rho_r) = (inner.rho, outer.rho);
    let sl1 = u_l - cs_l;
    let sl2 = u_r - cs_r;
    let sl = if sl1.val() < sl2.val() { sl1 } else { sl2 };
    let sr1 = u_r + cs_r;
    let sr2 = u_l + cs_l;
    let sr = if sr1.val() > sr2.val() { sr1 } else { sr2 };
    let numerator =
        u_r * rho_r * (sr - u_r) + u_l * rho_l * (u_l - sl) + (p_l - p_r);
    let denominator = rho_r * (sr - u_r) + rho_l * (u_l - sl);
    let d = denominator.val();
    if d == 0.0 || !d.is_finite() {
        return Err(BadFace);
    }
    let ss = numerator / denominator;
    let p_face_l = rho_l * (u_l - sl) * (u_l - ss) + p_l;
    let p_face_r = rho_r * (u_r - sr) * (u_r - ss) + p_r;
    Ok((ss, c(0.5) * (p_face_l + p_face_r)))
}

/// Convection cut-offs on start velocities (`turb_info.f90:181-208`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionCuts {
    /// `max_v_for_convection` (`km s^-1`; default `1e99`).
    pub max_v_kms: f64,
    /// `max_q_for_convection_with_hydro_on` (default `1e99`).
    pub max_q: f64,
    /// `max_v_div_cs_for_convection` (default `1e99`).
    pub max_v_div_cs: f64,
    /// `max_abs_du_div_cs_for_convection` (default `0.03`, `u_flag` only;
    /// `controls.defaults:3529`).
    pub max_abs_du_div_cs: f64,
}

impl Default for ConvectionCuts {
    fn default() -> Self {
        Self {
            max_v_kms: 1.0e99,
            max_q: 1.0e99,
            max_v_div_cs: 1.0e99,
            max_abs_du_div_cs: 0.03,
        }
    }
}

/// Whether MESA's hydro convection cuts force `no_mix` at face `k`
/// (`turb_info.f90:181-208`).
#[must_use]
pub fn cut_convection(
    k: usize,
    q_k: f64,
    vel: &[f64],
    cs_k: f64,
    u_flag: bool,
    cuts: ConvectionCuts,
) -> bool {
    let nz = vel.len();
    if cs_k <= 0.0 || k >= nz {
        return false;
    }
    let v_k = vel[k];
    if v_k / 1.0e5 > cuts.max_v_kms
        || q_k > cuts.max_q
        || v_k.abs() >= cs_k * cuts.max_v_div_cs
    {
        return true;
    }
    if u_flag {
        let abs_du_div_cs = if k == 0 {
            1.0e99
        } else if k + 1 < nz {
            (v_k - vel[k + 1]).abs().max((v_k - vel[k - 1]).abs()) / cs_k
        } else {
            0.0
        };
        if abs_du_div_cs > cuts.max_abs_du_div_cs {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod riemann_gravity_and_cuts_tests {
    use super::*;
    use spyres_next_num::{Exact, Plain};

    #[test]
    fn hllc_face_g_scales_gravity_by_fp_rot_and_convection_cuts_match_mesa() {
        let inner = Side {
            u: Plain::<Exact>::new(1.0e6),
            rho: Plain::new(1.0e-3),
            p: Plain::new(1.0e12),
            gamma1: Plain::new(4.0 / 3.0),
            dm: 1.0e32,
        };
        let outer = Side {
            u: Plain::<Exact>::new(1.2e6),
            rho: Plain::new(0.8e-3),
            p: Plain::new(0.9e12),
            gamma1: Plain::new(4.0 / 3.0),
            dm: 1.0e32,
        };
        let r = Plain::new(1.0e11);
        let g_m = 6.6743e-8 * 2.0e33;
        let (u1, p1) = hllc_face(inner, outer, r, g_m).unwrap();
        let (u2, p2) =
            hllc_face_g(inner, outer, r, Plain::new(g_m * 0.5)).unwrap();
        assert_eq!(
            hllc_face_g(inner, outer, r, Plain::new(g_m)).unwrap(),
            (u1, p1)
        );
        assert!(p2.val() != p1.val() || u2.val() != u1.val());

        let cuts = ConvectionCuts {
            max_v_kms: 100.0,
            max_q: 0.99,
            max_v_div_cs: 0.5,
            max_abs_du_div_cs: 0.25,
        };
        let vel = [0.0, 2.0e6, 5.0e6, 1.0e6];
        assert!(cut_convection(0, 0.5, &vel, 1.0e8, true, cuts));
        assert!(!cut_convection(1, 0.5, &vel, 1.0e8, true, cuts));
        assert!(cut_convection(1, 0.995, &vel, 1.0e8, true, cuts));
        assert!(cut_convection(2, 0.5, &vel, 1.0e7, true, cuts));
    }
}

/// The inner face of a cell for [`dudt_row`] (none for the innermost
/// cell): its pressure `p_face` (dyn cm^-2), radius `r` (cm) and
/// `g_m = G m` of the face (cm^3 s^-2).
#[derive(Debug, Clone, Copy)]
pub struct InnerFace<R> {
    /// [`hllc_face`]'s `P_face` at the cell's inner face.
    pub p_face: R,
    /// Radius of the inner face (cm).
    pub r: R,
    /// `G m` of the inner face (cm^3 s^-2).
    pub g_m: R,
}

/// The momentum row of a cell below the surface (dimensionless)
/// (`do1_dudt_eqn`, `hydro_riemann.f90:113-171`): with the outer face's
/// pressure `p_face` (dyn cm^-2), radius `r` (cm) and `g_m = G m`
/// (cm^3 s^-2), the inner face `inner` (`None` for the innermost cell),
/// the cell's pressure `p` (dyn cm^-2) and mass `dm` (g), the expected
/// `du/dt` is the sum of the inner flux `P_in A_in`, the outer flux
/// `-P_face A`, the geometric source `P (A - A_in)` and the gravity
/// `-G m (dm / 2) / r^2 - G m_in (dm / 2) / r_in^2`, over `dm`. The row is
/// `scal (du/dt - (u - u_start) / dt)` with the zone's [`dudt_scale`]
/// `scal`. The innermost cell has no inner flux and its geometric source
/// is `P A` (`:216-222`). MESA takes the actual `du/dt` from the solver's
/// accumulated correction `dxh_u / dt` (`:166-168`), the same number up to
/// the rounding of `u - u_start`.
///
/// Departure from MESA's summation (not its terms): MESA adds the five
/// forces in a compensated sum (`accurate_auto_diff_real_star_order1`);
/// here they are added in the same order in plain arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn dudt_row<R: Real>(
    (p_face, r, g_m): (R, R, R),
    inner: Option<InnerFace<R>>,
    p: R,
    dm: f64,
    (u, u_start): (R, f64),
    dt: f64,
    scal: f64,
) -> R {
    let c = R::cst;
    let area = c(FOUR_PI) * r * r;
    let inv_r2 = c(1.0) / (r * r);
    let flux_out = p_face * area;
    let gs_r = g_m * c(-0.5 * dm) * inv_r2;
    let (flux_in, geometry, gs_l) = match inner {
        None => (c(0.0), p * area, c(0.0)),
        Some(i) => {
            let area_in = c(FOUR_PI) * i.r * i.r;
            let inv_r2_in = c(1.0) / (i.r * i.r);
            (
                i.p_face * area_in,
                p * (area - area_in),
                i.g_m * c(-0.5 * dm) * inv_r2_in,
            )
        }
    };
    let gravity = gs_l + gs_r;
    let sum = flux_in - flux_out + geometry + gravity;
    let expected = sum / c(dm);
    let actual = (u - c(u_start)) / c(dt);
    c(scal) * (expected - actual)
}

/// The scale of a cell's momentum row (`hydro_riemann.f90:158-160`):
/// `dt max(|u_start|, cs_start) / (e_start + u_start^2 / 2)`, times
/// `1e-2` for the surface cell, from the start velocity `u_start`
/// (cm s^-1), sound speed `cs_start` (cm s^-1) and specific internal
/// energy `e_start` (erg g^-1) of the cell and the step `dt` (s).
#[must_use]
pub fn dudt_scale(
    dt: f64,
    u_start: f64,
    cs_start: f64,
    e_start: f64,
    surface: bool,
) -> f64 {
    let ie_plus_ke = e_start + 0.5 * u_start * u_start;
    let scal = dt * u_start.abs().max(cs_start) / ie_plus_ke;
    if surface {
        scal * 1e-2
    } else {
        scal
    }
}

/// The radius row of a face (dimensionless) (`do1_radius_eqn`,
/// `hydro_momentum.f90:577-587`): `u_face dt / r_start - expm1(ln r -
/// ln r_start)`, with the change of `ln r` over the step given as `dr_div_r0
/// = expm1(ln r - ln r_start)` (the caller forms it so that it is resolved
/// below the rounding of `ln r`).
#[inline]
pub fn radius_row<R: Real>(
    u_face: R,
    dt: f64,
    r_start: f64,
    dr_div_r0: R,
) -> R {
    u_face * R::cst(dt / r_start) - dr_div_r0
}

/// The radius row of a face where MESA forces `v = 0`
/// (`hydro_momentum.f90:561-575`): `u / cs_start`, from the cell's `u`
/// (not the face's) and its start sound speed (cm s^-1).
#[inline]
pub fn radius_row_forced<R: Real>(u: R, cs_start: f64) -> R {
    u / R::cst(cs_start)
}

/// The compression outer boundary (`set_compression_BC`,
/// `hydro_eqns.f90:1092-1096`), in the momentum row of cell 0:
/// `(rho_1 (ln rho_0 - ln rho_0^start) - rho_0 (ln rho_1 -
/// ln rho_1^start)) / dt` (g cm^-3 s^-1), with cell 0's and cell 1's
/// `ln rho` and their start values.
#[inline]
pub fn compression_bc<R: Real>(
    (ln_rho_0, ln_rho_0_start): (R, f64),
    (ln_rho_1, ln_rho_1_start): (R, f64),
    dt: f64,
) -> R {
    let c = R::cst;
    let (rho1, rho2) = (ln_rho_0.exp(), ln_rho_1.exp());
    let dlnd1 = ln_rho_0 - c(ln_rho_0_start);
    let dlnd2 = ln_rho_1 - c(ln_rho_1_start);
    (rho2 * dlnd1 - rho1 * dlnd2) / c(dt)
}

/// Inputs of [`dprad_dm_row`] at a face `k >= 1`.
#[derive(Debug, Clone, Copy)]
pub struct DpradFace<R> {
    /// Luminosity that radiation carries at the face (erg s^-1): the
    /// face's `L`, or its radiative part `K grad_T`
    /// ([`crate::mlt::radiative_l_per_gradient`]) where the held mixing
    /// type is convective.
    pub l_rad: R,
    /// Radius of the face (cm).
    pub r: R,
    /// Opacity of the cell below (cm^2 g^-1).
    pub kap: R,
    /// Opacity of the cell above (cm^2 g^-1).
    pub kap_out: R,
    /// Temperature of the cell below (K).
    pub t: R,
    /// Temperature of the cell above (K).
    pub t_out: R,
}

/// The temperature row of face `k >= 1` in its `dPrad/dm` form
/// (`do1_alt_dlnT_dm_eqn`, `hydro_temperature.f90:79-121`, without flux
/// limiting): `(dPrad_expected - dPrad_actual) / (e_start rho_start)`,
/// `dPrad_expected = -dm_bar kap_face L_rad / (c A^2)` with `kap_face =
/// alfa kap + (1 - alfa) kap_out` floored at `min_kap` (a constant below
/// it), and `dPrad_actual = a (T_out^4 - T^4) / 3`. `alfa = dm_out /
/// (dm_out + dm)` (`get_face_weights`), `dm_bar = (dm_out + dm) / 2`,
/// `scale = e_start rho_start` of the cell below.
#[allow(clippy::too_many_arguments)]
pub fn dprad_dm_row<R: Real>(
    f: DpradFace<R>,
    (dm_out, dm): (f64, f64),
    alfa: f64,
    scale: f64,
    min_kap: f64,
) -> R {
    let c = R::cst;
    let dm_bar = 0.5 * (dm_out + dm);
    let area = c(FOUR_PI) * f.r * f.r;
    let area2 = area * area;
    let kap_face = c(alfa) * f.kap + c(1.0 - alfa) * f.kap_out;
    let kap_face = if kap_face.val() < min_kap {
        c(min_kap)
    } else {
        kap_face
    };
    let expected = c(-dm_bar) * kap_face * f.l_rad / (c(C_LIGHT) * area2);
    let t4_out = (f.t_out * f.t_out) * (f.t_out * f.t_out);
    let t4 = (f.t * f.t) * (f.t * f.t);
    let p_rad_out = c(A_RAD / 3.0) * t4_out;
    let p_rad = c(A_RAD / 3.0) * t4;
    let actual = p_rad_out - p_rad;
    (expected - actual) / c(scale)
}

/// The work through a face per unit time (erg s^-1) (`eval1_work` with
/// `u_flag`, `hydro_energy.f90:675-677, 777`; `eval1_A_times_v_face_ad`,
/// `:790-812`): `4 pi r^2 u_face P_face`, without time centring.
#[inline]
pub fn face_work<R: Real>(r: R, u_face: R, p_face: R) -> R {
    R::cst(FOUR_PI) * (r * r) * u_face * p_face
}

/// Rate of a cell's specific kinetic energy (erg g^-1 s^-1) with `u_flag`
/// (`cell_specific_KE`, `star_utils.f90:2184-2200`; `get_dke_dt_dpe_dt`):
/// `(u^2 / 2 - u_start^2 / 2) / dt`.
#[inline]
pub fn kinetic_rate<R: Real>(u: R, u_start: f64, dt: f64) -> R {
    let c = R::cst;
    (c(0.5) * u * u - c(0.5 * u_start * u_start)) / c(dt)
}

/// The cell velocity a part's `new_u_flag` gives a state
/// (`set_u_flag`, `star/private/set_flags.f90:161-180`): from face
/// velocities `vel` (surface first) when the state has them, `u_k =
/// (v_k + v_{k+1}) / 2` with `v = 0` below the inner face, else zero.
#[must_use]
pub fn u_from_v(vel: Option<&[f64]>, nz: usize) -> Vec<f64> {
    match vel {
        None => vec![0.0; nz],
        Some(v) => (0..nz)
            .map(|k| 0.5 * (v[k] + v.get(k + 1).copied().unwrap_or(0.0)))
            .collect(),
    }
}

/// Applies a part's requests for face velocities (`v_flag`) and cell
/// velocities (`u_flag`) to the start state in MESA's order
/// (`star/job/run_star_support.f90:2056-2080`): face velocities added
/// first, then cell velocities added (from the face velocities when the
/// state has them, [`u_from_v`], which also drops the face velocities as
/// `set_u_flag` does, `set_flags.f90:183-185`), then face velocities
/// removed, then cell velocities removed. `None` asks for no change; a
/// state that already agrees keeps its values.
pub fn apply_flags(
    v_flag: Option<bool>,
    u_flag: Option<bool>,
    start: &mut spyres_next_engine::state::State,
) {
    let nz = start.n_zones();
    if v_flag == Some(true) && start.vel.is_none() {
        start.vel = Some(vec![0.0; nz]);
    }
    if u_flag == Some(true) {
        if start.u.is_none() {
            start.u = Some(u_from_v(start.vel.as_deref(), nz));
        }
        start.vel = None;
    }
    if v_flag == Some(false) {
        start.vel = None;
    }
    if u_flag == Some(false) {
        start.u = None;
    }
}
