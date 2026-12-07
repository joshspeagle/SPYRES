// SPDX-License-Identifier: GPL-3.0-or-later
//! `CAFEIN` 35-column dimensionless pulsation exporter (`star/private/pulse_cafein.f90`).

use spyres_const::{CGAS, CLIGHT, CRAD, M_SUN, PI, PI4, R_SUN};

use super::exporters::{at1, fortran_e_no_1p, gyre_err};
use crate::controls::StarError;
use crate::pulse::atm_unwired::store_point_data_atm_cafein;
use crate::pulse::fgong::build_atm_structure_parts;
use crate::pulse::gyre_data::GyreDataInput;
use crate::pulse::utils::{
    eval_center_rho_strict as eval_center_rho,
    eval_center_strict as eval_center, eval_face_strict as eval_face,
};
use crate::state::model::StarModel;

const CAFEIN_GLOBAL_HEADERS: [&str; 13] = [
    "..................M(Msun)",
    "..................R(Rsun)",
    "..................L(Lsun)",
    "..............Pc(erg/cm3)",
    "....................Tc(K)",
    "..............rhoC(g/cm3)",
    "..................Teff(K)",
    "................sec_units",
    "..............grams_units",
    ".................cm_units",
    "................erg_units",
    "..................K_units",
    "...................unused",
];

const CAFEIN_COL_HEADERS: [&str; 35] = [
    "........................m",
    "...................logrho",
    ".....................logP",
    ".....................logT",
    "........................r",
    ".......................Vg",
    "....................Astar",
    "........................U",
    ".......................c1",
    ".......................N2",
    "..............L2/(l(l+1))",
    "........................g",
    ".......................Lr",
    "........................V",
    "............del_ad(noDim)",
    "...............del(noDim)",
    ".......................Cp",
    "......................v_t",
    "...........kappa_s(noDim)",
    "............eps_ad(noDim)",
    ".............eps_s(noDim)",
    "................c2_fitted",
    ".......................c3",
    ".......................c4",
    "...............dlnLr/dlnr",
    "..................P_scale",
    "........StartRadSurfLayer",
    "..........EndRadSurfLayer",
    "...................Gamma1",
    "..................entropy",
    "....................kappa",
    "...................chiRho",
    ".....................chiT",
    "..................U/Usurf",
    ".......................c2",
];

fn log_deriv(
    x: &[f64],
    y: &[f64],
    dy_a: Option<f64>,
    dy_b: Option<f64>,
) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![dy_a.or(dy_b).unwrap_or(0.0)];
    }
    let mut dy = vec![0.0_f64; n];
    dy[0] = match dy_a {
        Some(v) => v,
        None => x[0] / y[0] * (y[1] - y[0]) / (x[1] - x[0]),
    };
    for j in 1..(n - 1) {
        dy[j] = x[j] / y[j] * (y[j + 1] - y[j - 1]) / (x[j + 1] - x[j - 1]);
    }
    dy[n - 1] = match dy_b {
        Some(v) => v,
        None => {
            x[n - 1] / y[n - 1] * (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
        }
    };
    dy
}

/// Evaluates one `CAFEIN` envelope face (`get_cafein_data::store_point_data_env`,
/// `star/private/pulse_cafein.f90:381-497`).
#[allow(clippy::too_many_arguments)]
fn store_point_data_env(
    s: &GyreDataInput<'_>,
    cp_slice: &[f64],
    lns_slice: &[f64],
    sh_slice: &[f64],
    k: usize,
    nz: usize,
    m_star: f64,
    r_star: f64,
    cgrav1: f64,
) -> Result<([f64; 35], f64), StarError> {
    let dq = s.dq;
    let m = at1(s.m_grav, k);
    let r = at1(s.r, k);
    let l = at1(s.l, k);
    let rho = if s.interpolate_rho_for_pulse_data {
        eval_face(dq, s.rho, k, 1, nz).map_err(gyre_err)?
    } else {
        crate::pulse::utils::eval_face_rho_strict(s, k, 1, nz)
            .map_err(gyre_err)?
    };
    let p = eval_face(dq, s.peos, k, 1, nz).map_err(gyre_err)?;
    let t = eval_face(dq, s.t, k, 1, nz).map_err(gyre_err)?;
    let logrho = spyres_math::log10(rho);
    let logp = spyres_math::log10(p);
    let logt = spyres_math::log10(t);
    let nabla_ad = eval_face(dq, s.grada, k, 1, nz).map_err(gyre_err)?;
    let nabla = at1(s.grad_t, k);
    let c_p = eval_face(dq, cp_slice, k, 1, nz).map_err(gyre_err)?;
    let chi_t = eval_face(dq, s.chi_t, k, 1, nz).map_err(gyre_err)?;
    let chi_rho = eval_face(dq, s.chi_rho, k, 1, nz).map_err(gyre_err)?;
    let delta = chi_t / chi_rho;
    let gamma1 = eval_face(dq, s.gamma1, k, 1, nz).map_err(gyre_err)?;
    let entropy =
        spyres_math::exp(eval_face(dq, lns_slice, k, 1, nz).map_err(gyre_err)?);
    let kap = eval_face(dq, s.opacity, k, 1, nz).map_err(gyre_err)?;
    let kap_rho =
        eval_face(dq, s.d_opacity_dlnd, k, 1, nz).map_err(gyre_err)? / kap;
    let kap_t =
        eval_face(dq, s.d_opacity_dlnt, k, 1, nz).map_err(gyre_err)? / kap;
    let kap_ad = nabla_ad * kap_t + kap_rho / gamma1;
    let kap_s_val = kap_t - delta * kap_rho;
    let eps = eval_face(dq, s.eps_nuc, k, 1, nz).map_err(gyre_err)?;
    let (eps_rho, eps_t) = if eps.abs() > 1.0e-99 {
        (
            eval_face(dq, s.d_epsnuc_dlnd, k, 1, nz).map_err(gyre_err)? / eps,
            eval_face(dq, s.d_epsnuc_dlnt, k, 1, nz).map_err(gyre_err)? / eps,
        )
    } else {
        (0.0, 0.0)
    };
    let eps_ad = nabla_ad * eps_t + eps_rho / gamma1;
    let eps_s = eps_t - delta * eps_rho;

    let g = at1(s.grav, k);
    let n2 = crate::pulse::utils::eval_face_a_ast_strict(s, k, 1, nz)
        .map_err(gyre_err)?
        * g
        / r;
    let l2_ll1 = gamma1 * p / (rho * spyres_math::pow2(r));
    let p_scale = at1(sh_slice, k);
    let v = rho * g * r / p;
    let v_g = v / gamma1;
    let a_s = n2 * r / g;
    let u = PI4 * rho * spyres_math::pow3(r) / m;

    let lr_j =
        16.0 * PI * r * CRAD * CLIGHT * spyres_math::powi_f90(t, 4) * nabla * v
            / (3.0 * kap * rho);
    let c_1 = spyres_math::pow3(r / r_star) * (m_star / m);
    let c_2 = (kap_ad - 4.0 * nabla_ad) * v * nabla;
    let c_3 = PI4 * spyres_math::pow3(r) * rho * eps / lr_j;
    let c_4 = PI4 * spyres_math::pow3(r) * rho * t * c_p / lr_j
        * (cgrav1 * m_star / spyres_math::pow3(r_star)).sqrt();

    let mut row = [0.0_f64; 35];
    row[0] = m;
    row[1] = logrho;
    row[2] = logp;
    row[3] = logt;
    row[4] = r;
    row[5] = v_g;
    row[6] = a_s;
    row[7] = u;
    row[8] = c_1;
    row[9] = n2;
    row[10] = l2_ll1;
    row[11] = g;
    row[12] = l;
    row[13] = v;
    row[14] = nabla_ad;
    row[15] = nabla;
    row[16] = c_p;
    row[17] = delta;
    row[18] = kap_s_val;
    row[19] = eps_ad;
    row[20] = eps_s;
    row[22] = c_3;
    row[23] = c_4;
    row[25] = p_scale;
    row[28] = gamma1;
    row[29] = entropy;
    row[30] = kap;
    row[31] = chi_rho;
    row[32] = chi_t;
    row[34] = c_2;
    Ok((row, lr_j))
}

/// Evaluates the `CAFEIN` central point (`get_cafein_data::store_point_data_ctr`,
/// `star/private/pulse_cafein.f90:500-655`).
fn store_point_data_ctr(
    s: &GyreDataInput<'_>,
    cp_slice: &[f64],
    lns_slice: &[f64],
    sh_slice: &[f64],
    nz: usize,
    m_star: f64,
    r_star: f64,
) -> Result<[f64; 35], StarError> {
    let rho = if s.interpolate_rho_for_pulse_data {
        eval_center(s.rmid, s.rho, 1, nz).map_err(gyre_err)?
    } else {
        eval_center_rho(s, nz)
    };
    let p = eval_center(s.rmid, s.peos, 1, nz).map_err(gyre_err)?;
    let t = eval_center(s.rmid, s.t, 1, nz).map_err(gyre_err)?;
    let logrho = spyres_math::log10(rho);
    let logp = spyres_math::log10(p);
    let logt = spyres_math::log10(t);
    let nabla_ad = eval_center(s.rmid, s.grada, 1, nz).map_err(gyre_err)?;
    let nabla = eval_center(s.r, s.grad_t, 1, nz).map_err(gyre_err)?;
    let c_p = eval_center(s.rmid, cp_slice, 1, nz).map_err(gyre_err)?;
    let chi_t = eval_center(s.rmid, s.chi_t, 1, nz).map_err(gyre_err)?;
    let chi_rho = eval_center(s.rmid, s.chi_rho, 1, nz).map_err(gyre_err)?;
    let delta = chi_t / chi_rho;
    let gamma1 = eval_center(s.rmid, s.gamma1, 1, nz).map_err(gyre_err)?;
    let entropy = spyres_math::exp(
        eval_center(s.rmid, lns_slice, 1, nz).map_err(gyre_err)?,
    );
    let kap = eval_center(s.rmid, s.opacity, 1, nz).map_err(gyre_err)?;
    let kap_rho =
        eval_center(s.rmid, s.d_opacity_dlnd, 1, nz).map_err(gyre_err)? / kap;
    let kap_t =
        eval_center(s.rmid, s.d_opacity_dlnt, 1, nz).map_err(gyre_err)? / kap;
    let eps = eval_center(s.rmid, s.eps_nuc, 1, nz).map_err(gyre_err)?;
    let (eps_rho, eps_t) = if eps.abs() > 1.0e-99 {
        (
            eval_center(s.rmid, s.d_epsnuc_dlnd, 1, nz).map_err(gyre_err)?
                / eps,
            eval_center(s.rmid, s.d_epsnuc_dlnt, 1, nz).map_err(gyre_err)?
                / eps,
        )
    } else {
        (0.0, 0.0)
    };
    let eps_ad = nabla_ad * eps_t + eps_rho / gamma1;
    let eps_s = eps_t - delta * eps_rho;
    let p_scale = eval_center(s.r, sh_slice, 1, nz).map_err(gyre_err)?;
    let cgrav_c = eval_center(s.r, s.cgrav, 1, nz).map_err(gyre_err)?;
    let cgrav_nz = at1(s.cgrav, nz);
    let c_1 = 3.0 * (m_star / spyres_math::pow3(r_star)) / (PI4 * rho);
    let c_3 = 9.0 * eps * kap * p
        / (16.0
            * PI
            * CRAD
            * CLIGHT
            * spyres_math::powi_f90(t, 4)
            * nabla
            * cgrav_c);
    let c_4 = 9.0 * t * c_p * kap * p
        / (16.0
            * PI
            * CRAD
            * CLIGHT
            * spyres_math::powi_f90(t, 4)
            * nabla
            * cgrav_c)
        * (cgrav_nz * m_star / spyres_math::pow3(r_star)).sqrt();

    let mut row = [0.0_f64; 35];
    row[1] = logrho;
    row[2] = logp;
    row[3] = logt;
    row[7] = 3.0;
    row[8] = c_1;
    row[10] = f64::MAX;
    row[14] = nabla_ad;
    row[15] = nabla;
    row[16] = c_p;
    row[17] = delta;
    row[18] = kap_t - delta * kap_rho;
    row[19] = eps_ad;
    row[20] = eps_s;
    row[22] = c_3;
    row[23] = c_4;
    row[25] = p_scale;
    row[28] = gamma1;
    row[29] = entropy;
    row[30] = kap;
    row[31] = chi_rho;
    row[32] = chi_t;
    Ok(row)
}

/// Evaluates `get_cafein_data` (`star/private/pulse_cafein.f90:38-654`)
/// returning `(global_data, point_data)` in dimensionless center-to-surface
/// order.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz == 0`, arrays are short,
/// `calculate_brunt_n2 = false`, or `build_atm` fails / hits an unported
/// non-`T_tau` atmosphere option.
pub fn get_cafein_data(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<([f64; 13], Vec<[f64; 35]>), StarError> {
    let nz = model.nz;
    if nz == 0 || model.ln_s.len() < nz || model.scale_height.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "get_cafein_data: model arrays shorter than nz",
        )));
    }
    let s = GyreDataInput::from_model(model).map_err(gyre_err)?;
    let atm_opt = if add_atmosphere {
        let ctx = s.atm.as_ref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "get_cafein_data: add_atmosphere requires GyreAtmInput",
            ))
        })?;
        Some(build_atm_structure_parts(&s, ctx).map_err(gyre_err)?)
    } else {
        None
    };
    let n_atm = atm_opt.as_ref().map_or(0, |a| a.points.len());
    if add_atmosphere && n_atm < 2 {
        return Err(StarError::InvalidInput(String::from(
            "get_cafein_data: build_atm returned fewer than 2 points",
        )));
    }
    let nn_atm = n_atm.saturating_sub(1);
    let nn_env = if keep_surface_point { nz } else { nz - 1 };
    let expected_nn = nn_env + nn_atm + usize::from(add_center_point);

    let m_star = at1(s.m_grav, 1);
    let r_star = R_SUN * s.photosphere_r;
    let p_c = eval_center(s.rmid, s.peos, 1, nz).map_err(gyre_err)?;
    let t_c = eval_center(s.rmid, s.t, 1, nz).map_err(gyre_err)?;
    let rho_c = eval_center(s.rmid, s.rho, 1, nz).map_err(gyre_err)?;
    let cgrav1 = at1(s.cgrav, 1);
    let s_units = (spyres_math::pow3(r_star) / (cgrav1 * m_star)).sqrt();
    let g_units = m_star;
    let cm_units = r_star;
    let erg_units = cgrav1 * spyres_math::pow2(m_star) / r_star;
    let k_units = cgrav1 * spyres_math::pow2(m_star) / (r_star * CGAS);
    let global_data = [
        m_star / M_SUN,
        r_star / R_SUN,
        at1(s.l, 1),
        p_c,
        t_c,
        rho_c,
        model.teff,
        s_units,
        g_units,
        cm_units,
        erg_units,
        k_units,
        0.0,
    ];

    let mut pd: Vec<[f64; 35]> = Vec::with_capacity(expected_nn);
    let mut l_rad: Vec<f64> = Vec::with_capacity(expected_nn);
    let cp_slice = &model.cp[..nz];
    let lns_slice = &model.ln_s[..nz];
    let sh_slice = &model.scale_height[..nz];

    if let Some(ref atm) = atm_opt {
        for atm_pt in &atm.points[..nn_atm] {
            let (row, lr_j) =
                store_point_data_atm_cafein(&s, atm_pt, m_star, r_star);
            pd.push(row);
            l_rad.push(lr_j);
        }
    }

    for k in 1..=nz {
        if k == 1 && !keep_surface_point {
            continue;
        }
        let (row, lr_j) = store_point_data_env(
            &s, cp_slice, lns_slice, sh_slice, k, nz, m_star, r_star, cgrav1,
        )?;
        pd.push(row);
        l_rad.push(lr_j);
    }

    if add_center_point {
        let row = store_point_data_ctr(
            &s, cp_slice, lns_slice, sh_slice, nz, m_star, r_star,
        )?;
        pd.push(row);
        l_rad.push(0.0);
    }

    if pd.len() != expected_nn {
        return Err(StarError::InvalidInput(String::from(
            "Invalid cell index in get_cafein_data",
        )));
    }

    pd.reverse();
    l_rad.reverse();
    let nn = pd.len();
    if nn > 0 {
        let r_vec: Vec<f64> = pd.iter().map(|row| row[4]).collect();
        let nad_vec: Vec<f64> = pd.iter().map(|row| row[14]).collect();
        let dnad = log_deriv(&r_vec, &nad_vec, Some(0.0), None);
        let dlnlr = log_deriv(&r_vec, &l_rad, Some(3.0), None);
        let u_surf = pd[nn - 1][7];
        let mut surf_r_rad_end = 0.0_f64;
        for row in &pd {
            surf_r_rad_end = row[4];
            if row[9] < 0.0 {
                break;
            }
        }
        let log_rho_u =
            spyres_math::log10(g_units / spyres_math::pow3(cm_units));
        let log_p_u =
            spyres_math::log10(erg_units / spyres_math::pow3(cm_units));
        let log_t_u = spyres_math::log10(k_units);
        let s2 = s_units * s_units;
        let g_u = cm_units / s2;
        let l_u = erg_units / s_units;
        let cp_u = erg_units / (k_units * g_units);
        let kap_u = cm_units * cm_units / g_units;

        for (j, row) in pd.iter_mut().enumerate() {
            row[34] += row[14] * (dnad[j] + row[13]);
            row[21] = row[34];
            row[24] = dlnlr[j];
            row[33] = row[7] / u_surf;
            row[26] = r_star;
            row[27] = surf_r_rad_end;

            row[0] /= g_units;
            row[4] /= cm_units;
            row[12] /= l_u;
            row[1] -= log_rho_u;
            row[2] -= log_p_u;
            row[3] -= log_t_u;
            row[9] *= s2;
            row[10] *= s2;
            row[11] /= g_u;
            row[16] /= cp_u;
            row[25] /= cm_units;
            row[26] /= cm_units;
            row[27] /= cm_units;
            row[29] /= cp_u;
            row[30] /= kap_u;
        }
    }
    Ok((global_data, pd))
}

/// Formats `CAFEIN` data (`write_cafein_data`, `star/private/pulse_cafein.f90:657-720`).
#[must_use]
pub fn write_cafein_data(
    global_data: &[f64; 13],
    point_data: &[[f64; 35]],
) -> String {
    let mut out = String::with_capacity(1024 + point_data.len() * 900);
    for h in CAFEIN_GLOBAL_HEADERS {
        out.push_str(h);
    }
    out.push('\n');
    for &v in global_data {
        out.push(' ');
        out.push_str(&fortran_e_no_1p(v, 24, 14, 3));
    }
    out.push_str("\n\n");
    for h in CAFEIN_COL_HEADERS {
        out.push_str(h);
    }
    out.push('\n');
    for row in point_data {
        for &v in row {
            out.push(' ');
            out.push_str(&fortran_e_no_1p(v, 24, 14, 3));
        }
        out.push('\n');
    }
    out
}

/// Exports `model` in `CAFEIN` 35-column dimensionless ASCII format
/// (`star/private/pulse_cafein.f90`, center-to-surface ordering).
#[must_use]
pub fn export_cafein(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> String {
    match get_cafein_data(
        model,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    ) {
        Ok((g, p)) => write_cafein_data(&g, &p),
        Err(_) => write_cafein_data(&[0.0; 13], &[]),
    }
}
