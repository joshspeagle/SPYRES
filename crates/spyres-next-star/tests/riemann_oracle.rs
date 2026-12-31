// SPDX-License-Identifier: GPL-3.0-or-later
//! `u_flag` rows of [`spyres_next_star::riemann`] against the frozen
//! engine's transcriptions of MESA `26.4.1` on one three-cell model:
//! the HLLC face (`do_uface_and_Pface`), the cell momentum row
//! (`do1_dudt_eqn`), the compression outer boundary, the face work and the
//! `dPrad/dm` temperature row, values and partials (`#2225`).
//!
//! The new engine's partials come from dual numbers whose slots are the
//! frozen engine's (`I_LND_M1` ... `I_V_P1`), so both sides are compared
//! slot by slot.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::too_many_lines)]

use spyres_const::{MixingType, L_SUN, M_SUN, R_SUN, STANDARD_CGRAV};
use spyres_eos::I_GAMMA1;
use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::riemann::{
    compression_bc, dprad_dm_row, dudt_row, dudt_scale, face_work, hllc_face,
    DpradFace, InnerFace, Side,
};
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::hydro::eqns::{
    compute_x_scale, set_compression_bc, HenyeySystem,
};
use spyres_star::hydro::riemann_ad::{
    do1_riemann_momentum_eqn, do_uface_and_pface,
};
use spyres_star::hydro::riemann_eqns::eval1_work_u_flag_ad;
use spyres_star::hydro::temperature::try_do1_temperature_eqn;
use spyres_star::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LND_M1, I_LND_P1, I_LNR_00, I_LNR_P1,
    I_LNT_00, I_LNT_M1, I_LNT_P1, I_L_00, I_V_00, I_V_M1, I_V_P1,
};
use spyres_star::StarModel;

/// The frozen engine's slots `I_LND_M1 ..= I_V_P1`.
const N: usize = 15;
type D = Dual<Exact, N>;

/// Ideal gas, `P = C rho T`.
const IDEAL_GAS_C: f64 = 1.0e8;

fn sync_ideal_gas_eos(m: &mut StarModel) {
    for k in 0..m.nz {
        m.rho[k] = spyres_math::exp(m.lnd[k]);
        m.t[k] = spyres_math::exp(m.ln_t[k]);
        m.r[k] = spyres_math::exp(m.ln_r[k]);
        let p = IDEAL_GAS_C * m.rho[k] * m.t[k];
        m.pgas[k] = p;
        m.prad[k] = 0.0;
        m.peos[k] = p;
        m.ln_pgas[k] = spyres_math::log(p);
        m.ln_peos[k] = m.ln_pgas[k];
        m.gamma1[k] = 5.0 / 3.0;
        m.csound[k] = (m.gamma1[k] * p / m.rho[k]).sqrt();
        m.eos_d_dlnd[k][I_GAMMA1] = 0.0;
        m.eos_d_dlnt[k][I_GAMMA1] = 0.0;
        m.ln_peos_ad[k] =
            StarAdOrder1::from_dlnd_dlnt_00(m.ln_peos[k], 1.0, 1.0);
    }
}

/// Three cells moving outward at different speeds, away from their start
/// values, with the start state saved before the move.
fn model() -> StarModel {
    let controls = StarControls {
        u_flag: true,
        use_compression_outer_bc: true,
        use_dprad_dm_form_of_t_gradient_eqn: true,
        ..StarControls::default()
    };
    let nz = 3;
    let mut m =
        StarModel::new(nz, vec![1], StarJobControls::default(), controls);
    m.dt = 10.0;
    m.m_center = 0.0;
    m.r_center = 0.1 * R_SUN;
    m.dq = vec![0.2, 0.3, 0.5];
    m.mstar = M_SUN;
    m.xmstar = M_SUN;
    m.set_qs().expect("set_qs");
    m.set_xqs().expect("set_xqs");
    m.set_m_and_dm();
    m.cgrav = vec![STANDARD_CGRAV; nz];
    m.lnd = vec![-2.0, -1.0, 0.0];
    m.ln_t = vec![14.0, 15.0, 16.0];
    m.ln_r = vec![
        spyres_math::log(1.0 * R_SUN),
        spyres_math::log(0.7 * R_SUN),
        spyres_math::log(0.4 * R_SUN),
    ];
    m.lum = vec![2.0 * L_SUN, 1.8 * L_SUN, 1.5 * L_SUN];
    m.energy = vec![1.0e13, 1.5e13, 2.0e13];
    m.opacity = vec![0.4, 0.5, 0.6];
    m.d_opacity_dlnd = vec![0.01, -0.02, 0.03];
    m.d_opacity_dlnt = vec![-0.1, 0.05, -0.2];
    m.u = vec![1.0e5, 2.0e5, 3.0e5];
    sync_ideal_gas_eos(&mut m);
    m.pack_xh();
    m.set_m_grav_and_grav().expect("set_m_grav_and_grav");
    m.set_rmid().expect("set_rmid");
    m.save_start_values().expect("save_start_values");
    m.save_old_values();
    m.lnd[1] += 0.01;
    m.lnd[0] -= 0.003;
    m.ln_r[1] += 0.01;
    m.u[1] += 5.0e3;
    m.u[0] -= 2.0e3;
    m.aux.dxh_u = m.u.iter().zip(&m.u_start).map(|(u, us)| u - us).collect();
    m.aux.dxh_lnd =
        m.lnd.iter().zip(&m.lnd_start).map(|(a, b)| a - b).collect();
    sync_ideal_gas_eos(&mut m);
    m
}

/// Cell `k` as the new engine's side of a face, with its unknowns in the
/// frozen slots `(lnd, lnT, u)`.
fn side(m: &StarModel, k: usize, slots: (usize, usize, usize)) -> Side<D> {
    let (sd, st, su) = slots;
    let ln_rho = D::var(m.lnd[k], sd);
    let ln_p = D::with_partials(m.ln_peos[k], &[sd, st], &[1.0, 1.0]);
    Side {
        u: D::var(m.u[k], su),
        rho: ln_rho.exp(),
        p: ln_p.exp(),
        gamma1: D::cst(m.gamma1[k]),
        dm: m.dm[k],
    }
}

const OWN: (usize, usize, usize) = (I_LND_00, I_LNT_00, I_V_00);
const OUT: (usize, usize, usize) = (I_LND_M1, I_LNT_M1, I_V_M1);
const INN: (usize, usize, usize) = (I_LND_P1, I_LNT_P1, I_V_P1);

/// The new engine's face `k`, in the stencil of the cell below it
/// (`shift`: 0, of the cell itself; the inner face of cell `k - 1` is
/// asked for with the cell-`k - 1` stencil, so its sides are `INN`, `OWN`).
fn face(m: &StarModel, k: usize, inner_slots: bool) -> (D, D) {
    let (a, b, lnr) = if inner_slots {
        (INN, OWN, I_LNR_P1)
    } else {
        (OWN, OUT, I_LNR_00)
    };
    hllc_face(
        side(m, k, a),
        side(m, k - 1, b),
        D::var(m.ln_r[k], lnr).exp(),
        m.cgrav[k] * m.m_grav[k],
    )
    .expect("hllc face")
}

fn close(label: &str, a: f64, b: f64, rtol: f64) {
    let scale = a.abs().max(b.abs());
    assert!(
        (a - b).abs() <= rtol * scale,
        "{label}: new {a:.17e}, frozen {b:.17e}"
    );
}

fn close_ad(label: &str, a: &D, b: &StarAdOrder1, rtol: f64) {
    close(&format!("{label} value"), a.val(), b.val, rtol);
    let scale = b.d1[..N].iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    for i in 0..N {
        assert!(
            (a.d[i] - b.d1[i]).abs() <= rtol * scale,
            "{label} slot {i}: new {:.17e}, frozen {:.17e}",
            a.d[i],
            b.d1[i]
        );
    }
}

fn sys(m: &StarModel) -> HenyeySystem {
    HenyeySystem::new(m.nz, m.layout.nvar(false), compute_x_scale(m, false))
}

/// The frozen row `i_equ` of cell `k` with its partials in the frozen
/// slots, unscaled.
fn frozen_row(
    m: &StarModel,
    s: &HenyeySystem,
    k: usize,
    i_equ: usize,
) -> StarAdOrder1 {
    let nvar = s.nvar;
    let mut out = StarAdOrder1::constant(s.equ[k * nvar + i_equ]);
    let vars = [
        m.layout.i_lnd,
        m.layout.i_lnt,
        m.layout.i_lnr,
        m.layout.i_lum,
        m.layout.i_u.expect("i_u"),
    ];
    for (g, j) in vars.iter().enumerate() {
        for (pos, kv) in [(0, k.checked_sub(1)), (1, Some(k)), (2, Some(k + 1))]
        {
            let Some(kv) = kv.filter(|kv| *kv < m.nz) else {
                continue;
            };
            let idx = k * nvar * nvar + i_equ * nvar + j;
            let blk = match pos {
                0 => s.lblk[idx],
                1 => s.dblk[idx],
                _ => s.ublk[idx],
            };
            out.d1[3 * g + pos] = blk / s.x_scale[kv * nvar + j];
        }
    }
    out
}

#[test]
fn hllc_faces_match_the_frozen_engine_in_value_and_partials() {
    let mut m = model();
    do_uface_and_pface(&mut m).expect("frozen faces");
    for k in 1..m.nz {
        let (u_face, p_face) = face(&m, k, false);
        close_ad(&format!("u_face {k}"), &u_face, &m.aux.u_face_ad[k], 1e-13);
        close_ad(&format!("P_face {k}"), &p_face, &m.aux.p_face_ad[k], 1e-13);
    }
}

#[test]
fn momentum_rows_match_the_frozen_engine_inside_and_at_the_centre() {
    let mut m = model();
    do_uface_and_pface(&mut m).expect("frozen faces");
    let i_equ = m.layout.i_dv_dt;
    for k in 1..m.nz {
        let mut s = sys(&m);
        do1_riemann_momentum_eqn(&m, k, &mut s).expect("frozen momentum");
        let frozen = frozen_row(&m, &s, k, i_equ);
        let (_, p_face) = face(&m, k, false);
        let r = D::var(m.ln_r[k], I_LNR_00).exp();
        let inner = (k + 1 < m.nz).then(|| {
            let (_, p_in) = face(&m, k + 1, true);
            InnerFace {
                p_face: p_in,
                r: D::var(m.ln_r[k + 1], I_LNR_P1).exp(),
                g_m: D::cst(m.cgrav[k + 1] * m.m[k + 1]),
            }
        });
        let own = side(&m, k, OWN);
        let scal = dudt_scale(
            m.dt,
            m.u_start[k],
            m.aux.csound_start[k],
            m.energy_start[k],
            false,
        );
        let row = dudt_row(
            (p_face, r, D::cst(m.cgrav[k] * m.m[k])),
            inner,
            own.p,
            m.dm[k],
            (own.u, m.u_start[k]),
            m.dt,
            scal,
        );
        close_ad(&format!("du/dt row {k}"), &row, &frozen, 1e-11);
    }
}

#[test]
fn compression_boundary_matches_the_frozen_engine() {
    let m = model();
    let mut s = sys(&m);
    set_compression_bc(&m, &mut s).expect("frozen compression");
    let frozen = frozen_row(&m, &s, 0, m.layout.i_dv_dt);
    let row = compression_bc(
        (D::var(m.lnd[0], I_LND_00), m.lnd_start[0]),
        (D::var(m.lnd[1], I_LND_P1), m.lnd_start[1]),
        m.dt,
    );
    close_ad("compression", &row, &frozen, 1e-13);
}

#[test]
fn face_work_matches_the_frozen_engine() {
    let mut m = model();
    do_uface_and_pface(&mut m).expect("frozen faces");
    for k in 1..m.nz {
        let (u_face, p_face) = face(&m, k, false);
        let w = face_work(D::var(m.ln_r[k], I_LNR_00).exp(), u_face, p_face);
        close_ad(
            &format!("work {k}"),
            &w,
            &eval1_work_u_flag_ad(&m, k),
            1e-13,
        );
    }
}

/// Whether MESA takes the radiative part of `L` in the `dPrad/dm` row at a
/// face (`hydro_temperature.f90:87-89`): `log T <= max_logT_for_mlt` of
/// the cell below, the held mixing type convective, `gradr > 0` and
/// `|gradr - gradT| > 1e-5 |gradr|`.
fn takes_radiative_part(
    log_t: f64,
    max_log_t_for_mlt: f64,
    convective: bool,
    gradr: f64,
    grad_t: f64,
) -> bool {
    log_t <= max_log_t_for_mlt
        && convective
        && gradr > 0.0
        && (gradr - grad_t).abs() > gradr.abs() * 1e-5
}

#[test]
fn dprad_rows_match_the_frozen_engine_radiative_and_convective() {
    for convective in [false, true] {
        let mut m = model();
        let k = 1;
        let (gradr, grad_t) = (0.6, 0.4);
        m.mixing_type[k] = if convective {
            MixingType::ConvectiveMixing
        } else {
            MixingType::NoMixing
        };
        m.gradr[k] = gradr;
        m.gradt[k] = grad_t;
        m.gradr_ad[k] = StarAdOrder1::constant(gradr);
        m.gradt_ad[k] = StarAdOrder1::constant(grad_t);
        let mut s = sys(&m);
        try_do1_temperature_eqn(&m, k, &mut s).expect("frozen dPrad");
        let frozen = frozen_row(&m, &s, k, m.layout.i_equ_l);
        let kap = |j: usize, sd: usize, st: usize| {
            D::with_partials(
                m.opacity[j],
                &[sd, st],
                &[m.d_opacity_dlnd[j], m.d_opacity_dlnt[j]],
            )
        };
        let takes = takes_radiative_part(
            m.ln_t[k] / spyres_const::LN10,
            99.0,
            convective,
            gradr,
            grad_t,
        );
        assert_eq!(takes, convective);
        let alfa = m.dm[k - 1] / (m.dm[k - 1] + m.dm[k]);
        let row = dprad_dm_row(
            DpradFace {
                l_rad: if takes {
                    D::var(m.lum[k], I_L_00) * D::cst(grad_t) / D::cst(gradr)
                } else {
                    D::var(m.lum[k], I_L_00)
                },
                r: D::var(m.ln_r[k], I_LNR_00).exp(),
                kap: kap(k, I_LND_00, I_LNT_00),
                kap_out: kap(k - 1, I_LND_M1, I_LNT_M1),
                t: D::var(m.ln_t[k], I_LNT_00).exp(),
                t_out: D::var(m.ln_t[k - 1], I_LNT_M1).exp(),
            },
            (m.dm[k - 1], m.dm[k]),
            alfa,
            m.energy_start[k] * spyres_math::exp(m.lnd_start[k]),
            1e-4,
        );
        close_ad(
            &format!("dPrad convective={convective}"),
            &row,
            &frozen,
            1e-12,
        );
    }
}
