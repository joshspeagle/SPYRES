// SPDX-License-Identifier: GPL-3.0-only
//! GYRE evolutionary models built from MESA's pulsation data:
//! `mesa_file_m` (`model/mesa_file_m.fypp`: `read_mesa_model`,
//! `init_mesa_model` and the versioned `extract_data_*_`), `evol_model_t`
//! (`model/evol_model_m.fypp`) and the `model_util_m` helpers
//! (`model/model_util_m.fypp`). Interpolation lives in [`crate::interp`].

use crate::constants::GyreConstants;
use crate::grid::{fmax, Grid, Point};
use crate::interp::{deriv, CubicInterp, InterpR, LinearInterp};
use crate::par::ModelPar;
use crate::GyreError;

/// Structure coefficient indices (`include/model.inc`, `COEFF_NAMES`),
/// 1-based as upstream.
pub mod idx {
    /// `I_V_2` (`V_2`).
    pub const V_2: usize = 1;
    /// `I_AS` (`As`).
    pub const AS: usize = 2;
    /// `I_U` (`U`).
    pub const U: usize = 3;
    /// `I_C_1` (`c_1`).
    pub const C_1: usize = 4;
    /// `I_GAMMA_1` (`Gamma_1`).
    pub const GAMMA_1: usize = 5;
    /// `I_UPS_T` (`ups_T`).
    pub const UPS_T: usize = 6;
    /// `I_NABLA_AD` (`nabla_ad`).
    pub const NABLA_AD: usize = 7;
    /// `I_NABLA` (`nabla`).
    pub const NABLA: usize = 8;
    /// `I_BETA_RAD` (`beta_rad`).
    pub const BETA_RAD: usize = 9;
    /// `I_C_LUM` (`c_lum`).
    pub const C_LUM: usize = 10;
    /// `I_C_RAD` (`c_rad`).
    pub const C_RAD: usize = 11;
    /// `I_C_THN` (`c_thn`).
    pub const C_THN: usize = 12;
    /// `I_C_THK` (`c_thk`).
    pub const C_THK: usize = 13;
    /// `I_C_EPS` (`c_eps`).
    pub const C_EPS: usize = 14;
    /// `I_C_EGV` (`c_egv`).
    pub const C_EGV: usize = 15;
    /// `I_EPS_RHO` (`eps_rho`).
    pub const EPS_RHO: usize = 16;
    /// `I_EPS_T` (`eps_T`).
    pub const EPS_T: usize = 17;
    /// `I_KAP_RHO` (`kap_rho`).
    pub const KAP_RHO: usize = 18;
    /// `I_KAP_T` (`kap_T`).
    pub const KAP_T: usize = 19;
    /// `I_OMEGA_ROT` (`Omega_rot`).
    pub const OMEGA_ROT: usize = 20;
    /// `I_LAST`.
    pub const LAST: usize = 20;
}

fn p2(x: f64) -> f64 {
    x * x
}

fn p3(x: f64) -> f64 {
    // powi_as_mults chain for 3 (see `powi.rs`).
    let x2 = x * x;
    x * x2
}

fn p4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// `N_COLS_V0_01` (`mesa_file_m.fypp:34`).
const N_COLS_V0_01: usize = 18;
/// `N_COLS_V0_19` (`mesa_file_m.fypp:35`).
const N_COLS_V0_19: usize = 18;
/// `N_COLS_V1_0X` (`mesa_file_m.fypp:36`).
const N_COLS_V1_0X: usize = 18;
/// `N_COLS_V1_20` (`mesa_file_m.fypp:37`).
const N_COLS_V1_20: usize = 19;

/// `snap_points(dx_snap, x, m)` (`model_util_m.fypp:52-112`); `m` is the
/// optional argument.
///
/// # Errors
///
/// [`GyreError::Assert`] when `m` and `x` differ in size.
pub fn snap_points(
    dx_snap: f64,
    x: &mut [f64],
    mut m: Option<&mut [f64]>,
) -> Result<(), GyreError> {
    if let Some(m) = m.as_deref() {
        if m.len() != x.len() {
            return Err(GyreError::Assert("array size mismatch"));
        }
    }
    // Central point
    if x[0] > 0.0 && x[0] < dx_snap {
        x[0] = 0.0;
        if let Some(m) = m.as_deref_mut() {
            m[0] = 0.0;
        }
    }
    // Other points
    for i in 1..x.len() - 1 {
        if x[i + 1] - x[i] > 0.0 && x[i + 1] - x[i] < dx_snap {
            let x_snap = 0.5 * (x[i + 1] + x[i]);
            x[i] = x_snap;
            x[i + 1] = x_snap;
            if let Some(m) = m.as_deref_mut() {
                let m_snap = 0.5 * (m[i + 1] + m[i]);
                m[i] = m_snap;
                m[i + 1] = m_snap;
            }
        }
    }
    Ok(())
}

/// `model_coeff_i(name)` (`model_util_m.fypp:158-210`). Upstream has no
/// `ups_T` or `c_lum` case.
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid name.
pub fn model_coeff_i(name: &str) -> Result<usize, GyreError> {
    Ok(match name {
        "V_2" => idx::V_2,
        "A*" => idx::AS,
        "U" => idx::U,
        "c_1" => idx::C_1,
        "Gamma_1" => idx::GAMMA_1,
        "nabla" => idx::NABLA,
        "nabla_ad" => idx::NABLA_AD,
        "beta_rad" => idx::BETA_RAD,
        "c_rad" => idx::C_RAD,
        "c_thn" => idx::C_THN,
        "c_thk" => idx::C_THK,
        "c_eps" => idx::C_EPS,
        "c_egv" => idx::C_EGV,
        "eps_rho" => idx::EPS_RHO,
        "eps_T" => idx::EPS_T,
        "kap_rho" => idx::KAP_RHO,
        "kap_T" => idx::KAP_T,
        "Omega_rot" => idx::OMEGA_ROT,
        _ => return Err(GyreError::Abort("invalid coefficient name")),
    })
}

/// `model_dcoeff_i(name)` (`model_util_m.fypp:214-234`): the index of the
/// coefficient `name` differentiates (`'d'` prefix), else `0`.
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid name after the prefix.
pub fn model_dcoeff_i(name: &str) -> Result<usize, GyreError> {
    match name.strip_prefix('d') {
        Some(name_) => model_coeff_i(name_),
        None => Ok(0),
    }
}

/// `model_coeff_name(i)` (`model_util_m.fypp:238-290`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid index.
pub fn model_coeff_name(i: usize) -> Result<&'static str, GyreError> {
    Ok(match i {
        idx::V_2 => "V_2",
        idx::AS => "A*",
        idx::U => "U",
        idx::C_1 => "c_1",
        idx::GAMMA_1 => "Gamma_1",
        idx::NABLA => "nabla",
        idx::NABLA_AD => "nabla_ad",
        idx::BETA_RAD => "beta_rad",
        idx::C_RAD => "c_rad",
        idx::C_THN => "c_thn",
        idx::C_THK => "c_thk",
        idx::C_EPS => "c_eps",
        idx::C_EGV => "c_egv",
        idx::EPS_RHO => "eps_rho",
        idx::EPS_T => "eps_T",
        idx::KAP_RHO => "kap_rho",
        idx::KAP_T => "kap_T",
        idx::OMEGA_ROT => "Omega_rot",
        _ => return Err(GyreError::Abort("invalid coefficient index")),
    })
}

/// `model_dcoeff_name(i)` (`model_util_m.fypp:294-309`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid index.
pub fn model_dcoeff_name(i: usize) -> Result<String, GyreError> {
    let name = model_coeff_name(i)?;
    Ok(if name.is_empty() {
        String::new()
    } else {
        format!("d{name}")
    })
}

/// A committed `evol_model_t`.
#[derive(Debug, Clone)]
pub struct EvolModel {
    /// Model grid `gr`.
    pub gr: Grid,
    /// `M_star` (g).
    pub m_star: f64,
    /// `R_star` (cm).
    pub r_star: f64,
    /// `L_star` (erg/s).
    pub l_star: f64,
    constrain_derivs: bool,
    s_i: i32,
    defined: [bool; idx::LAST + 1],
    /// Interpolants `in(s, i)`, indexed `[s - s_i][i]`.
    interp: Vec<Vec<Option<InterpR>>>,
}

/// Builder state of `evol_model_t` before `commit`.
struct EvolBuilder {
    gr: Grid,
    add_center: bool,
    coeffs: Vec<Vec<f64>>,
    defined: [bool; idx::LAST + 1],
    m_star: f64,
    r_star: f64,
    l_star: f64,
    repair_as: bool,
    constrain_derivs: bool,
    interp_type: String,
    deriv_type: String,
}

/// `repair_coeff_(gr, coeff)` (`evol_model_m.fypp:238-276`).
fn repair_coeff_(gr: &Grid, coeff: &mut [f64]) {
    let s_i = gr.s_i();
    let s_o = gr.s_o();
    for s in s_i..=s_o {
        let j_i = gr.j_s_i(s);
        let j_o = gr.j_s_o(s);
        // Fortran `coeff(j)` is `coeff[j-1]`, `gr%pt(j)` is `gr.pt[j-1]`.
        let c = |j: usize| j - 1;
        if s > s_i && j_i + 2 <= j_o {
            coeff[c(j_i)] = coeff[c(j_i + 1)]
                + (gr.pt[c(j_i)].x - gr.pt[c(j_i + 1)].x)
                    * (coeff[c(j_i + 2)] - coeff[c(j_i + 1)])
                    / (gr.pt[c(j_i + 2)].x - gr.pt[c(j_i + 1)].x);
        }
        if s < s_o && j_o >= j_i + 2 {
            coeff[c(j_o)] = coeff[c(j_o - 1)]
                + (gr.pt[c(j_o)].x - gr.pt[c(j_o - 1)].x)
                    * (coeff[c(j_o - 1)] - coeff[c(j_o - 2)])
                    / (gr.pt[c(j_o - 1)].x - gr.pt[c(j_o - 2)].x);
        }
    }
}

impl EvolBuilder {
    /// `evol_model_t(x, M_star, R_star, L_star, ml_p)`
    /// (`evol_model_m.fypp:96-167`).
    fn new(
        x: &[f64],
        m_star: f64,
        r_star: f64,
        l_star: f64,
        ml_p: &ModelPar,
    ) -> Result<Self, GyreError> {
        let (gr, add_center) = if ml_p.add_center && x[0] != 0.0 {
            // grid_t([0._RD,x]) (evol_model_m.fypp:113)
            let mut x0 = Vec::with_capacity(x.len() + 1);
            x0.push(0.0);
            x0.extend_from_slice(x);
            (Grid::from_x(&x0)?, true)
        } else {
            (Grid::from_x(x)?, false)
        };
        Ok(Self {
            coeffs: vec![Vec::new(); idx::LAST + 1],
            gr,
            add_center,
            defined: [false; idx::LAST + 1],
            m_star,
            r_star,
            l_star,
            repair_as: ml_p.repair_as,
            constrain_derivs: ml_p.constrain_derivs,
            interp_type: ml_p.interp_type.clone(),
            deriv_type: ml_p.deriv_type.clone(),
        })
    }

    /// `define(i, coeff)` (`evol_model_m.fypp:171-234`).
    fn define(&mut self, i: usize, coeff: Vec<f64>) -> Result<(), GyreError> {
        if !(1..=idx::LAST).contains(&i) {
            return Err(GyreError::Assert("Invalid index"));
        }
        if self.add_center {
            if coeff.len() + 1 != self.gr.n() {
                return Err(GyreError::Assert("array size mismatch"));
            }
            // evol_model_m.fypp:185-211
            let coeff_0 = match i {
                idx::U => 3.0,
                idx::AS => 0.0,
                _ => {
                    let x_1 = self.gr.pt[1].x;
                    let x_2 = self.gr.pt[2].x;
                    (p2(x_2) * coeff[0] - p2(x_1) * coeff[1])
                        / (p2(x_2) - p2(x_1))
                }
            };
            let mut c = Vec::with_capacity(coeff.len() + 1);
            c.push(coeff_0);
            c.extend(coeff);
            self.coeffs[i] = c;
        } else {
            if coeff.len() != self.gr.n() {
                return Err(GyreError::Assert("array size mismatch"));
            }
            self.coeffs[i] = coeff;
        }
        self.defined[i] = true;
        if i == idx::AS && self.repair_as {
            repair_coeff_(&self.gr, &mut self.coeffs[i]);
        }
        Ok(())
    }

    /// `commit()` with `linear_interp_()` or `cubic_interp_()`
    /// (`evol_model_m.fypp:280-413`).
    fn commit(self) -> Result<EvolModel, GyreError> {
        let linear = match self.interp_type.as_str() {
            "LINEAR" => true,
            "CUBIC" => false,
            _ => return Err(GyreError::Abort("invalid deriv_type")),
        };
        let s_i = self.gr.s_i();
        let s_o = self.gr.s_o();
        let mut interp: Vec<Vec<Option<InterpR>>> =
            (s_i..=s_o).map(|_| vec![None; idx::LAST + 1]).collect();
        // Upstream loops coefficient-major, segment-minor.
        for i in 1..=idx::LAST {
            if !self.defined[i] {
                continue;
            }
            for s in s_i..=s_o {
                let j_i = self.gr.j_s_i(s);
                let j_o = self.gr.j_s_o(s);
                let x: Vec<f64> =
                    self.gr.pt[j_i - 1..j_o].iter().map(|p| p.x).collect();
                let coeff = &self.coeffs[i][j_i - 1..j_o];
                let row = usize::try_from(s - s_i)
                    .map_err(|_| GyreError::Assert("invalid segment"))?;
                interp[row][i] = Some(if linear {
                    InterpR::Linear(LinearInterp::new(&x, coeff)?)
                } else {
                    // Evaluate derivatives
                    let dcoeff_dx = if x[0] == 0.0 {
                        deriv(&x, coeff, &self.deriv_type, Some(0.0), None)?
                    } else {
                        deriv(&x, coeff, &self.deriv_type, None, None)?
                    };
                    InterpR::Cubic(CubicInterp::new(&x, coeff, &dcoeff_dx)?)
                });
            }
        }
        Ok(EvolModel {
            gr: self.gr,
            m_star: self.m_star,
            r_star: self.r_star,
            l_star: self.l_star,
            constrain_derivs: self.constrain_derivs,
            s_i,
            defined: self.defined,
            interp,
        })
    }
}

/// The point arrays `init_mesa_model` extracts, one entry per point
/// (`mesa_file_m.fypp:158-189` locals).
struct MesaData {
    r: Vec<f64>,
    m_r: Vec<f64>,
    l_r: Vec<f64>,
    p: Vec<f64>,
    rho: Vec<f64>,
    t: Vec<f64>,
    n2: Vec<f64>,
    gamma_1: Vec<f64>,
    nabla_ad: Vec<f64>,
    ups_t: Vec<f64>,
    nabla: Vec<f64>,
    eps: Vec<f64>,
    eps_rho: Vec<f64>,
    eps_t: Vec<f64>,
    eps_grav: Vec<f64>,
    kap: Vec<f64>,
    kap_rho: Vec<f64>,
    kap_t: Vec<f64>,
    omega_rot: Vec<f64>,
}

/// `CHECK_BOUNDS(SIZE(point_data, 1), n_cols)`.
fn check_cols(point_data: &[Vec<f64>], n_cols: usize) -> Result<(), GyreError> {
    if point_data.iter().any(|row| row.len() != n_cols) {
        return Err(GyreError::Assert("point_data column count mismatch"));
    }
    Ok(())
}

/// `where (eps /= 0) eps_rho = eps_eps_rho/eps ... elsewhere 0`
/// (`extract_data_v0_19_`, `_v1_0X_`, `_v1_20_`).
fn eps_derivs(
    eps: &[f64],
    eps_eps_rho: &[f64],
    eps_eps_t: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = eps.len();
    let mut eps_rho = vec![0.0; n];
    let mut eps_t = vec![0.0; n];
    for j in 0..n {
        if eps[j] != 0.0 {
            eps_rho[j] = eps_eps_rho[j] / eps[j];
            eps_t[j] = eps_eps_t[j] / eps[j];
        }
    }
    (eps_rho, eps_t)
}

/// `extract_data_v0_01_` (`mesa_file_m.fypp:300-359`).
fn extract_data_v0_01_(
    point_data: &[Vec<f64>],
    m_star: f64,
) -> Result<MesaData, GyreError> {
    check_cols(point_data, N_COLS_V0_01)?;
    let n = point_data.len();
    let col = |c: usize| -> Vec<f64> {
        point_data.iter().map(|row| row[c - 1]).collect()
    };
    let r = col(1);
    let m_r: Vec<f64> =
        col(2).iter().map(|&c2| c2 / (1.0 + c2) * m_star).collect();
    let l_r = col(3);
    let p = col(4);
    let t = col(5);
    let rho = col(6);
    let nabla = col(7);
    let n2 = col(8);
    let (c9, c10, c11, c12) = (col(9), col(10), col(11), col(12));
    let gamma_1: Vec<f64> = (0..n).map(|j| c12[j] * c10[j] / c9[j]).collect();
    let ups_t: Vec<f64> = (0..n).map(|j| c11[j] / c12[j]).collect();
    let kap = col(13);
    let kap_t = col(14);
    let kap_rho = col(15);
    let eps = col(16);
    let eps_eps_t = col(17);
    let eps_eps_rho = col(18);
    let nabla_ad: Vec<f64> = (0..n)
        .map(|j| p[j] * ups_t[j] / (rho[j] * t[j] * c10[j]))
        .collect();
    let omega_rot = vec![0.0; n];
    // Evaluate eps_rho and eps_T from eps_eps_*; MAXLOC returns the first
    // maximal element.
    let mut k = 0;
    for j in 1..n {
        if eps_eps_t[j].abs() > eps_eps_t[k].abs() {
            k = j;
        }
    }
    let (eps_rho, eps_t) = if eps_eps_t[k].abs() >= 1e-3 * eps[k].abs() {
        (
            (0..n).map(|j| eps_eps_rho[j] / eps[j]).collect(),
            (0..n).map(|j| eps_eps_t[j] / eps[j]).collect(),
        )
    } else {
        (eps_eps_rho, eps_eps_t)
    };
    Ok(MesaData {
        r,
        m_r,
        l_r,
        p,
        rho,
        t,
        n2,
        gamma_1,
        nabla_ad,
        ups_t,
        nabla,
        eps,
        eps_rho,
        eps_t,
        eps_grav: Vec::new(),
        kap,
        kap_rho,
        kap_t,
        omega_rot,
    })
}

/// `extract_data_v0_19_` (`mesa_file_m.fypp:361-406`).
fn extract_data_v0_19_(
    point_data: &[Vec<f64>],
    m_star: f64,
) -> Result<MesaData, GyreError> {
    check_cols(point_data, N_COLS_V0_19)?;
    let col = |c: usize| -> Vec<f64> {
        point_data.iter().map(|row| row[c - 1]).collect()
    };
    let m_r: Vec<f64> =
        col(2).iter().map(|&c2| c2 / (1.0 + c2) * m_star).collect();
    let eps = col(15);
    let (eps_rho, eps_t) = eps_derivs(&eps, &col(17), &col(16));
    Ok(MesaData {
        r: col(1),
        m_r,
        l_r: col(3),
        p: col(4),
        t: col(5),
        rho: col(6),
        nabla: col(7),
        n2: col(8),
        gamma_1: col(9),
        nabla_ad: col(10),
        ups_t: col(11),
        kap: col(12),
        kap_t: col(13),
        kap_rho: col(14),
        eps,
        eps_rho,
        eps_t,
        eps_grav: Vec::new(),
        omega_rot: col(18),
    })
}

/// `extract_data_v1_0X_` (`mesa_file_m.fypp:408-458`).
fn extract_data_v1_0x_(point_data: &[Vec<f64>]) -> Result<MesaData, GyreError> {
    check_cols(point_data, N_COLS_V1_0X)?;
    let n = point_data.len();
    let col = |c: usize| -> Vec<f64> {
        point_data.iter().map(|row| row[c - 1]).collect()
    };
    let kap = col(12);
    let (kap_kap_t, kap_kap_rho) = (col(13), col(14));
    let eps = col(15);
    let (eps_rho, eps_t) = eps_derivs(&eps, &col(17), &col(16));
    let kap_t = (0..n).map(|j| kap_kap_t[j] / kap[j]).collect();
    let kap_rho = (0..n).map(|j| kap_kap_rho[j] / kap[j]).collect();
    Ok(MesaData {
        r: col(1),
        m_r: col(2),
        l_r: col(3),
        p: col(4),
        t: col(5),
        rho: col(6),
        nabla: col(7),
        n2: col(8),
        gamma_1: col(9),
        nabla_ad: col(10),
        ups_t: col(11),
        kap,
        kap_t,
        kap_rho,
        eps,
        eps_rho,
        eps_t,
        eps_grav: Vec::new(),
        omega_rot: col(18),
    })
}

/// `extract_data_v1_20_` (`mesa_file_m.fypp:460-509`).
fn extract_data_v1_20_(point_data: &[Vec<f64>]) -> Result<MesaData, GyreError> {
    check_cols(point_data, N_COLS_V1_20)?;
    let n = point_data.len();
    let col = |c: usize| -> Vec<f64> {
        point_data.iter().map(|row| row[c - 1]).collect()
    };
    let kap = col(12);
    let (kap_kap_t, kap_kap_rho) = (col(13), col(14));
    let eps = col(15);
    let (eps_rho, eps_t) = eps_derivs(&eps, &col(17), &col(16));
    let kap_t = (0..n).map(|j| kap_kap_t[j] / kap[j]).collect();
    let kap_rho = (0..n).map(|j| kap_kap_rho[j] / kap[j]).collect();
    Ok(MesaData {
        r: col(1),
        m_r: col(2),
        l_r: col(3),
        p: col(4),
        t: col(5),
        rho: col(6),
        nabla: col(7),
        n2: col(8),
        gamma_1: col(9),
        nabla_ad: col(10),
        ups_t: col(11),
        kap,
        kap_t,
        kap_rho,
        eps,
        eps_rho,
        eps_t,
        eps_grav: col(18),
        omega_rot: col(19),
    })
}

/// A Fortran record reader for the list-directed `read(unit, *)` calls of
/// `read_mesa_model`: items are whitespace- or comma-separated and a read
/// continues onto following records until satisfied.
pub(crate) struct ListReader<'a> {
    lines: Vec<&'a str>,
    /// Next record to read.
    pos: usize,
}

impl<'a> ListReader<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            lines: text.lines().collect(),
            pos: 0,
        }
    }

    /// `read(unit, *) item_1, ..., item_n`: consumes whole records.
    pub(crate) fn read_items(
        &mut self,
        n: usize,
    ) -> Result<Vec<&'a str>, GyreError> {
        let mut items = Vec::with_capacity(n);
        while items.len() < n {
            let Some(line) = self.lines.get(self.pos) else {
                return Err(GyreError::Abort("end of file in MESA model file"));
            };
            self.pos += 1;
            for tok in line.split(|c: char| c.is_whitespace() || c == ',') {
                if !tok.is_empty() && items.len() < n {
                    items.push(tok);
                }
            }
        }
        Ok(items)
    }

    /// `backspace(unit)`: position at the start of the last record read.
    /// (The record read last is the final one consumed.)
    fn backspace(&mut self) {
        self.pos -= 1;
    }

    /// `read(unit, *)` with no items: skips one record.
    pub(crate) fn skip_record(&mut self) {
        self.pos += 1;
    }

    /// The number of records left (the `count_loop` of
    /// `read(unit, *, END=100)`).
    pub(crate) fn records_left(&self) -> usize {
        self.lines.len().saturating_sub(self.pos)
    }
}

pub(crate) fn parse_real(tok: &str) -> Result<f64, GyreError> {
    let t: String = tok
        .chars()
        .map(|c| if c == 'd' || c == 'D' { 'e' } else { c })
        .collect();
    if let Ok(v) = t.parse::<f64>() {
        return Ok(v);
    }
    let bytes = t.as_bytes();
    for i in (1..bytes.len()).rev() {
        if (bytes[i] == b'+' || bytes[i] == b'-')
            && bytes[i - 1] != b'e'
            && bytes[i - 1] != b'E'
        {
            let mut fixed = String::with_capacity(t.len() + 1);
            fixed.push_str(&t[..i]);
            fixed.push('e');
            fixed.push_str(&t[i..]);
            if let Ok(v) = fixed.parse::<f64>() {
                return Ok(v);
            }
        }
    }
    Err(GyreError::Abort("invalid real in MESA model file"))
}

fn parse_int(tok: &str) -> Result<i64, GyreError> {
    tok.parse::<i64>()
        .map_err(|_| GyreError::Abort("invalid integer in MESA model file"))
}

/// `read_mesa_model(ml_p, ml)` (`mesa_file_m.fypp:58-139`), taking the
/// contents of the MESA-format file (the `open`/`close` of `ml_p%file` is
/// file I/O).
///
/// # Errors
///
/// [`GyreError::Abort`] for an unrecognized file version or malformed
/// input; [`GyreError::Assert`] for an index mismatch; model errors.
pub fn read_mesa_model(
    ml_p: &ModelPar,
    contents: &str,
    k: &GyreConstants,
) -> Result<EvolModel, GyreError> {
    let mut rd = ListReader::new(contents);
    // Read the header and determine the version
    let hdr = rd.read_items(5)?;
    let n = usize::try_from(parse_int(hdr[0])?)
        .map_err(|_| GyreError::Abort("invalid point count"))?;
    let global_data = [
        parse_real(hdr[1])?,
        parse_real(hdr[2])?,
        parse_real(hdr[3])?,
    ];
    let version = i32::try_from(parse_int(hdr[4])?)
        .map_err(|_| GyreError::Abort("invalid version"))?;
    // Read the data
    let n_cols = match version {
        1 => {
            rd.backspace();
            N_COLS_V0_01
        }
        19 => N_COLS_V0_19,
        100 | 101 => N_COLS_V1_0X,
        120 => N_COLS_V1_20,
        _ => return Err(GyreError::Abort("Unrecognized MESA file version")),
    };
    let mut point_data: Vec<Vec<f64>> = Vec::with_capacity(n);
    for kk in 1..=n {
        let items = rd.read_items(n_cols + 1)?;
        if usize::try_from(parse_int(items[0])?).ok() != Some(kk) {
            return Err(GyreError::Assert("index mismatch"));
        }
        point_data.push(
            items[1..]
                .iter()
                .map(|t| parse_real(t))
                .collect::<Result<_, _>>()?,
        );
    }
    // Initialize the model
    EvolModel::from_mesa(ml_p, &global_data, &point_data, version, k)
}

impl EvolModel {
    /// `init_mesa_model(ml_p, global_data, point_data, version, em)`
    /// (`mesa_file_m.fypp:143-296`). `point_data` is column-major
    /// `point_data(1:n_cols, 1:n)`, given here as one row of columns per
    /// point (`point_data[k][c]` is `point_data(c+1, k+1)`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for an unrecognized version;
    /// [`GyreError::Assert`] for a wrong column count.
    #[allow(clippy::too_many_lines)]
    pub fn from_mesa(
        ml_p: &ModelPar,
        global_data: &[f64],
        point_data: &[Vec<f64>],
        version: i32,
        k: &GyreConstants,
    ) -> Result<Self, GyreError> {
        let m_star = global_data[0];
        let r_star = global_data[1];
        let l_star = global_data[2];
        let n = point_data.len();
        let d = match version {
            1 => extract_data_v0_01_(point_data, m_star)?,
            19 => extract_data_v0_19_(point_data, m_star)?,
            100 | 101 => extract_data_v1_0x_(point_data)?,
            120 => extract_data_v1_20_(point_data)?,
            _ => {
                return Err(GyreError::Abort(
                    "unrecognized MESA memory version",
                ))
            }
        };
        let MesaData {
            r,
            mut m_r,
            l_r,
            p,
            rho,
            t,
            n2,
            gamma_1,
            nabla_ad,
            ups_t,
            nabla,
            eps,
            eps_rho,
            eps_t,
            eps_grav,
            kap,
            kap_rho,
            kap_t,
            mut omega_rot,
        } = d;

        // Snap grid points
        let mut x: Vec<f64> = r.iter().map(|&rr| rr / r_star).collect();
        snap_points(fmax(ml_p.dx_snap, f64::EPSILON), &mut x, Some(&mut m_r))?;

        // Calculate dimensionless structure data
        let pi = k.math.pi;
        let (g, a_rad, c_light) = (k.g_gravity, k.a_radiation, k.c_light);
        let mut v_2 = vec![0.0; n];
        let mut a_s = vec![0.0; n];
        let mut u = vec![0.0; n];
        let mut c_1 = vec![0.0; n];
        let mut c_lum = vec![0.0; n];
        for j in 0..n {
            if x[j] != 0.0 {
                v_2[j] = g * m_r[j] * rho[j] / (p[j] * r[j] * p2(x[j]));
                a_s[j] = p3(r[j]) * n2[j] / (g * m_r[j]);
                u[j] = 4.0 * pi * rho[j] * p3(r[j]) / m_r[j];
                c_1[j] = p3(r[j] / r_star) / (m_r[j] / m_star);
                c_lum[j] = (l_r[j] / l_star) / p3(x[j]);
            } else {
                v_2[j] = 4.0 * pi * g * p2(rho[0]) * p2(r_star) / (3.0 * p[0]);
                a_s[j] = 0.0;
                u[j] = 3.0;
                c_1[j] = 3.0 * (m_star / p3(r_star)) / (4.0 * pi * rho[j]);
                c_lum[j] = 4.0 * pi * rho[0] * eps[0] * p3(r_star) / l_star;
            }
        }
        let beta_rad: Vec<f64> =
            (0..n).map(|j| a_rad * p4(t[j]) / (3.0 * p[j])).collect();
        let c_p: Vec<f64> = (0..n)
            .map(|j| p[j] * ups_t[j] / (rho[j] * t[j] * nabla_ad[j]))
            .collect();
        let c_rad: Vec<f64> = (0..n)
            .map(|j| {
                16.0 * pi
                    * a_rad
                    * c_light
                    * p4(t[j])
                    * r_star
                    * nabla[j]
                    * v_2[j]
                    / (3.0 * kap[j] * rho[j] * l_star)
            })
            .collect();
        let sq = (g * m_star / p3(r_star)).sqrt();
        let c_thn: Vec<f64> = (0..n)
            .map(|j| c_p[j] * sq / (a_rad * c_light * kap[j] * p3(t[j])))
            .collect();
        let c_thk: Vec<f64> = (0..n)
            .map(|j| {
                4.0 * pi * rho[j] * t[j] * c_p[j] * sq * p3(r_star) / l_star
            })
            .collect();
        let c_eps: Vec<f64> = (0..n)
            .map(|j| 4.0 * pi * rho[j] * eps[j] * p3(r_star) / l_star)
            .collect();
        let c_egv: Vec<f64> = match version {
            120 => (0..n)
                .map(|j| 4.0 * pi * rho[j] * eps_grav[j] * p3(r_star) / l_star)
                .collect(),
            _ => vec![0.0; n],
        };
        let sq_o = (p3(r_star) / (g * m_star)).sqrt();
        for o in &mut omega_rot {
            *o *= sq_o;
        }

        // Initialize the evol_model_t
        let mut em = EvolBuilder::new(&x, m_star, r_star, l_star, ml_p)?;
        em.define(idx::V_2, v_2)?;
        em.define(idx::AS, a_s)?;
        em.define(idx::U, u)?;
        em.define(idx::C_1, c_1)?;
        em.define(idx::GAMMA_1, gamma_1)?;
        em.define(idx::UPS_T, ups_t)?;
        em.define(idx::NABLA_AD, nabla_ad)?;
        em.define(idx::NABLA, nabla)?;
        em.define(idx::BETA_RAD, beta_rad)?;
        em.define(idx::C_LUM, c_lum)?;
        em.define(idx::C_RAD, c_rad)?;
        em.define(idx::C_THN, c_thn)?;
        em.define(idx::C_THK, c_thk)?;
        em.define(idx::C_EPS, c_eps)?;
        em.define(idx::C_EGV, c_egv)?;
        em.define(idx::EPS_RHO, eps_rho)?;
        em.define(idx::EPS_T, eps_t)?;
        em.define(idx::KAP_RHO, kap_rho)?;
        em.define(idx::KAP_T, kap_t)?;
        em.define(idx::OMEGA_ROT, omega_rot)?;
        em.commit()
    }

    /// `is_defined(i)` (`evol_model_m.fypp:614-630`).
    #[must_use]
    pub fn is_defined(&self, i: usize) -> bool {
        self.defined[i]
    }

    fn interp_for(&self, i: usize, pt: Point) -> Result<&InterpR, GyreError> {
        let s = usize::try_from(pt.s - self.s_i)
            .map_err(|_| GyreError::Assert("invalid segment"))?;
        self.interp
            .get(s)
            .and_then(|row| row[i].as_ref())
            .ok_or(GyreError::Assert("undefined coefficient"))
    }

    /// `coeff(i, pt)` (`evol_model_m.fypp:419-446`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for out-of-bounds interpolation or an
    /// undefined coefficient.
    pub fn coeff(&self, i: usize, pt: Point) -> Result<f64, GyreError> {
        self.interp_for(i, pt)?.eval_f(pt.x)
    }

    /// `dcoeff(i, pt)` (`evol_model_m.fypp:450-537`).
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn dcoeff(&self, i: usize, pt: Point) -> Result<f64, GyreError> {
        let x = pt.x;
        if self.constrain_derivs
            && (i == idx::V_2 || i == idx::U || i == idx::C_1)
        {
            match i {
                idx::V_2 => {
                    let v_2 = self.coeff(idx::V_2, pt)?;
                    let a_s = self.coeff(idx::AS, pt)?;
                    let u = self.coeff(idx::U, pt)?;
                    let gamma_1 = self.coeff(idx::GAMMA_1, pt)?;
                    Ok(v_2 * p2(x) - v_2 * p2(x) / gamma_1 - a_s + u - 3.0)
                }
                idx::U => {
                    let v_2 = self.coeff(idx::V_2, pt)?;
                    let a_s = self.coeff(idx::AS, pt)?;
                    let u = self.coeff(idx::U, pt)?;
                    let gamma_1 = self.coeff(idx::GAMMA_1, pt)?;
                    Ok(-(v_2 * p2(x) / gamma_1) - a_s - u + 3.0)
                }
                _ => {
                    let u = self.coeff(idx::U, pt)?;
                    Ok(3.0 - u)
                }
            }
        } else if pt.x == 0.0 {
            Ok(0.0)
        } else {
            let ci = self.interp_for(i, pt)?;
            let f = ci.eval_f(x)?;
            let df_dx = ci.eval_df_dx(x)?;
            Ok(spyres_math::f_div_mesa(
                spyres_math::f_mul_mesa(x, df_dx),
                f,
            ))
        }
    }

    /// `M_r(pt)` (`evol_model_m.fypp:541-555`).
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn m_r(&self, pt: Point) -> Result<f64, GyreError> {
        Ok(self.m_star * (p3(pt.x) / self.coeff(idx::C_1, pt)?))
    }

    /// `P(pt)` (`evol_model_m.fypp:559-574`).
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn p(&self, pt: Point, k: &GyreConstants) -> Result<f64, GyreError> {
        let u = self.coeff(idx::U, pt)?;
        let c_1 = self.coeff(idx::C_1, pt)?;
        let v_2 = self.coeff(idx::V_2, pt)?;
        Ok((k.g_gravity * p2(self.m_star)
            / (4.0 * k.math.pi * p4(self.r_star)))
            * (u / (p2(c_1) * v_2)))
    }

    /// `rho(pt)` (`evol_model_m.fypp:578-592`).
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn rho(&self, pt: Point, k: &GyreConstants) -> Result<f64, GyreError> {
        let u = self.coeff(idx::U, pt)?;
        let c_1 = self.coeff(idx::C_1, pt)?;
        Ok((self.m_star / (4.0 * k.math.pi * p3(self.r_star))) * (u / c_1))
    }

    /// `T(pt)` (`evol_model_m.fypp:596-610`); `x**0.25` is the intrinsic
    /// real power, which `evol_model_m.o` (`__evol_model_m_MOD_t`) compiles
    /// to a tail call of the host libm `pow` (glibc 2.39), not CRMATH.
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn t(&self, pt: Point, k: &GyreConstants) -> Result<f64, GyreError> {
        let beta_rad = self.coeff(idx::BETA_RAD, pt)?;
        let p = self.p(pt, k)?;
        Ok(spyres_math::libm_pow(
            3.0 * beta_rad * p / k.a_radiation,
            0.25,
        ))
    }

    /// `is_vacuum(pt)` (`evol_model_m.fypp:634-650`).
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn is_vacuum(&self, pt: Point) -> Result<bool, GyreError> {
        Ok(self.coeff(idx::U, pt)? == 0.0)
    }

    /// `Delta_p(x_i, x_o)` (`evol_model_m.fypp:654-711`): the
    /// dimensionless acoustic large separation, by a midpoint rule.
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn delta_p(&self, x_i: f64, x_o: f64) -> Result<f64, GyreError> {
        let gr = Grid::nest(&self.gr, x_i, x_o);
        let mut sum = 0.0_f64;
        for s in gr.s_i()..=gr.s_o() {
            let j_i = gr.j_s_i(s);
            let j_o = gr.j_s_o(s);
            for j in j_i..j_o {
                let (a, b) = (gr.pt[j - 1].x, gr.pt[j].x);
                let pt = Point {
                    s,
                    x: 0.5 * (a + b),
                };
                let v_2 = self.coeff(idx::V_2, pt)?;
                let c_1 = self.coeff(idx::C_1, pt)?;
                let gamma_1 = self.coeff(idx::GAMMA_1, pt)?;
                sum += (c_1 * v_2 / gamma_1).sqrt() * (b - a);
            }
        }
        Ok(0.5 / sum)
    }

    /// `Delta_g(x_i, x_o, lambda)` (`evol_model_m.fypp:715-771`),
    /// dimensionless g-mode inverse period separation by a midpoint rule.
    ///
    /// # Errors
    ///
    /// As [`Self::coeff`].
    pub fn delta_g(
        &self,
        x_i: f64,
        x_o: f64,
        lambda: f64,
    ) -> Result<f64, GyreError> {
        let gr = Grid::nest(&self.gr, x_i, x_o);
        let mut sum = 0.0_f64;
        for s in gr.s_i()..=gr.s_o() {
            let j_i = gr.j_s_i(s);
            let j_o = gr.j_s_o(s);
            for j in j_i..j_o {
                let pt = Point {
                    s,
                    x: 0.5 * (gr.pt[j - 1].x + gr.pt[j].x),
                };
                let as_val = self.coeff(idx::AS, pt)?;
                let c_1 = self.coeff(idx::C_1, pt)?;
                sum += (fmax(as_val / c_1, 0.0).sqrt() / pt.x)
                    * (gr.pt[j].x - gr.pt[j - 1].x);
            }
        }
        let pi = crate::math_m::MathConstants::init().pi;
        Ok(lambda.sqrt() / (2.0 * (pi * pi)) * sum)
    }

    /// `grid()` (`evol_model_m.fypp:775-788`).
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.gr.clone()
    }

    /// `check_model(ml, i_req)` (`model_util_m.fypp:116-154`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] when a required coefficient is missing.
    pub fn check(&self, i_req: &[usize]) -> Result<(), GyreError> {
        let mut missing_coeffs = false;
        for &i in i_req {
            if !self.is_defined(i) {
                if !missing_coeffs {
                    println!(
                        "Model lacks the following structure coefficients:"
                    );
                    missing_coeffs = true;
                }
                println!("   {}", model_coeff_name(i)?);
            }
        }
        if missing_coeffs {
            return Err(GyreError::Abort("model check failed"));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "unit_tests/inline/model.rs"]
mod tests;
