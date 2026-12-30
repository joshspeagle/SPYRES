// SPDX-License-Identifier: GPL-3.0-or-later
//! Roche-potential tidal distortion tables $(f_P, f_T, i_{\mathrm{rot}}, \psi)$
//! and synchronicity blending switch for binary stars
//! (`use_tidal_deformation`, `binary/private/binary_roche_deformation.f90`,
//! Fabry, Marchant & Sana 2022, A&A 661, A123).
//!
//! Tables are loaded from `SPYRES_DATA_DIR/roche_data` or, if absent,
//! `MESA_DIR/data/roche_data` (`fp_data.txt`, `ft_data.txt`, `irot_data.txt`,
//! `psi_data.txt`), failing loudly with an explicit error if neither holds all
//! four files.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spyres_const::{MSUN, ONE_THIRD, PI, SECDAY, STANDARD_CGRAV};
use spyres_next_star::rotation::TidalDeformation;

use crate::orbit::eval_rlobe;
use crate::BinaryKernelError;

/// Finite-difference step $\Delta(r / R_L) = 10^{-4}$ used for logarithmic
/// radius derivatives (`nudge` in `binary_roche_deformation.f90:43`).
pub const ROCHE_NUDGE: f64 = 1.0e-4;

/// Default synchronicity sigmoid midpoint (`binary_controls.defaults:1481`).
pub const DEFAULT_F_SYNC_SWITCH_FROM_ROT_DEFOR: f64 = 0.8;
/// Default synchronicity sigmoid width (`binary_controls.defaults:1482`).
pub const DEFAULT_F_SYNC_SWITCH_WIDTH: f64 = 0.1;
/// Default synchronicity sigmoid cutoff (`binary_controls.defaults:1483`).
pub const DEFAULT_F_SYNC_SWITCH_LIM: f64 = 0.01;

const ROCHE_FILES: [&str; 4] = [
    "fp_data.txt",
    "ft_data.txt",
    "irot_data.txt",
    "psi_data.txt",
];

/// Fortran `minsd` semantics matching `spyres_autodiff::f_min_mesa`: returns
/// `b` when `b < a`, propagates `NaN` if either operand is `NaN`.
#[inline]
fn f_min_mesa(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a
    }
}

/// 2D rectilinear grid table loaded from `roche_data/*_data.txt`.
#[derive(Debug, Clone)]
pub struct RocheTable2D {
    /// Grid coordinates $x_i = \log_{10}(M_{\mathrm{other}} / M_{\mathrm{this}})$.
    pub xs: Vec<f64>,
    /// Grid coordinates $y_j = r / R_L$.
    pub ys: Vec<f64>,
    /// Row-major values `values[i * ny + j]` of length `xs.len() * ys.len()`.
    pub values: Vec<f64>,
}

impl RocheTable2D {
    /// Parses a single MESA `roche_data/*_data.txt` file
    /// (`setup_interpolator`, `binary_roche_deformation.f90:89-129`).
    ///
    /// # Errors
    /// Returns an error string on truncated input, invalid dimensions,
    /// non-ascending axes, or malformed floats.
    pub fn parse_ascii(text: &str) -> Result<Self, String> {
        let mut tokens = text.split_whitespace();
        let nx_tok = tokens
            .next()
            .ok_or_else(|| "empty Roche deformation table".to_owned())?;
        let nx: usize = nx_tok.parse().map_err(|e| {
            format!("invalid nx '{nx_tok}' in Roche table: {e}")
        })?;
        if nx < 2 {
            return Err(format!(
                "invalid nx={nx} in Roche table (must be >= 2)"
            ));
        }
        let mut xs = Vec::with_capacity(nx);
        for _ in 0..nx {
            let tok = tokens
                .next()
                .ok_or_else(|| "truncated x-grid in Roche table".to_owned())?;
            xs.push(parse_float_token(tok)?);
        }
        for i in 0..(nx - 1) {
            if xs[i]
                .partial_cmp(&xs[i + 1])
                .is_none_or(|ord| ord != std::cmp::Ordering::Less)
            {
                return Err(format!(
                    "non-ascending x-grid in Roche table at index {i}: {} >= {}",
                    xs[i],
                    xs[i + 1]
                ));
            }
        }
        let ny_tok = tokens
            .next()
            .ok_or_else(|| "missing ny in Roche table".to_owned())?;
        let ny: usize = ny_tok.parse().map_err(|e| {
            format!("invalid ny '{ny_tok}' in Roche table: {e}")
        })?;
        if ny < 2 {
            return Err(format!(
                "invalid ny={ny} in Roche table (must be >= 2)"
            ));
        }
        let mut ys = Vec::with_capacity(ny);
        for _ in 0..ny {
            let tok = tokens
                .next()
                .ok_or_else(|| "truncated y-grid in Roche table".to_owned())?;
            ys.push(parse_float_token(tok)?);
        }
        for i in 0..(ny - 1) {
            if ys[i]
                .partial_cmp(&ys[i + 1])
                .is_none_or(|ord| ord != std::cmp::Ordering::Less)
            {
                return Err(format!(
                    "non-ascending y-grid in Roche table at index {i}: {} >= {}",
                    ys[i],
                    ys[i + 1]
                ));
            }
        }
        let mut values = Vec::with_capacity(nx * ny);
        for _ in 0..(nx * ny) {
            let tok = tokens.next().ok_or_else(|| {
                "truncated values grid in Roche table".to_owned()
            })?;
            values.push(parse_float_token(tok)?);
        }
        Ok(Self { xs, ys, values })
    }

    /// Evaluates the 2D Steffen piecewise-monotonic cubic interpolant at
    /// `(lq, ar_in)` with half-open bounds matching `do_evbipm_db`
    /// (`interp_2d/private/bipm_db.f90:51-118`).
    ///
    /// # Errors
    /// Returns an error string when grid dimensions are `< 2` or `(lq, ar_in)`
    /// lies outside `[xs[0], xs[nx-1]) x [ys[0], ys[ny-1])`.
    pub fn eval_bipm(&self, lq: f64, ar_in: f64) -> Result<f64, String> {
        let (nx, ny) = (self.xs.len(), self.ys.len());
        if nx < 2 || ny < 2 {
            return Err(format!(
                "do_evbipm_db: invalid Roche grid dimensions ({nx} x {ny})"
            ));
        }
        if !(lq >= self.xs[0] && lq < self.xs[nx - 1]) {
            return Err(format!(
                "do_evbipm_db: lq={lq} out of bounds [{}, {})",
                self.xs[0],
                self.xs[nx - 1]
            ));
        }
        if !(ar_in >= self.ys[0] && ar_in < self.ys[ny - 1]) {
            return Err(format!(
                "do_evbipm_db: ar={ar_in} out of bounds [{}, {})",
                self.ys[0],
                self.ys[ny - 1]
            ));
        }
        let ix = self
            .xs
            .partition_point(|&xv| xv <= lq)
            .saturating_sub(1)
            .min(nx - 2);
        let iy = self
            .ys
            .partition_point(|&yv| yv <= ar_in)
            .saturating_sub(1)
            .min(ny - 2);
        let (ix0, ix1) = (ix.saturating_sub(1), (ix + 2).min(nx - 1));
        let (iy0, iy1) = if ny >= 4 {
            let jlo = if iy == 0 {
                0
            } else if iy >= ny - 2 {
                ny - 4
            } else {
                iy - 1
            };
            (jlo, jlo + 3)
        } else {
            (0, ny - 1)
        };
        let (x_sub, y_sub) = (&self.xs[ix0..=ix1], &self.ys[iy0..=iy1]);
        let mut col_vals = [0.0_f64; 4];
        for (ky, jy) in (iy0..=iy1).enumerate() {
            let mut row_vals = [0.0_f64; 4];
            for (kx, jx) in (ix0..=ix1).enumerate() {
                row_vals[kx] = self.values[jx * ny + jy];
            }
            col_vals[ky] =
                steffen_1d_local(x_sub, &row_vals[..x_sub.len()], ix - ix0, lq);
        }
        Ok(steffen_1d_local(
            y_sub,
            &col_vals[..y_sub.len()],
            iy - iy0,
            ar_in,
        ))
    }

    /// Evaluates the table matching `eval_{fp,ft,irot,psi}`
    /// (`binary_roche_deformation.f90:133-197`), clamping only
    /// `ar_in >= ys[ny - 1]` to `ys[ny - 1] - 2 * ROCHE_NUDGE`.
    #[must_use]
    pub fn eval(&self, lq: f64, ar_in: f64) -> f64 {
        let ny = self.ys.len();
        if ny < 2 {
            return f64::NAN;
        }
        let ar = if ar_in >= self.ys[ny - 1] {
            self.ys[ny - 1] - 2.0 * ROCHE_NUDGE
        } else {
            ar_in
        };
        self.eval_bipm(lq, ar).unwrap_or(f64::NAN)
    }
}

fn parse_float_token(tok: &str) -> Result<f64, String> {
    if tok.eq_ignore_ascii_case("-inf") || tok.eq_ignore_ascii_case("-infinity")
    {
        return Ok(f64::NEG_INFINITY);
    }
    if tok.eq_ignore_ascii_case("inf")
        || tok.eq_ignore_ascii_case("+inf")
        || tok.eq_ignore_ascii_case("infinity")
    {
        return Ok(f64::INFINITY);
    }
    if tok.eq_ignore_ascii_case("nan") {
        return Ok(f64::NAN);
    }
    tok.parse::<f64>()
        .map_err(|e| format!("invalid float '{tok}' in Roche table: {e}"))
}

fn fortran_sign1(v: f64) -> f64 {
    if v == 0.0 {
        1.0
    } else {
        1.0_f64.copysign(v)
    }
}

fn steffen_1d_local(xs: &[f64], ys: &[f64], k: usize, x: f64) -> f64 {
    let n = xs.len();
    if n < 2 || k + 1 >= n {
        return f64::NAN;
    }
    if n == 2 {
        let h0 = xs[1] - xs[0];
        let s0 = (ys[1] - ys[0]) / h0;
        return ys[0] + (x - xs[0]) * s0;
    }
    let mut h = [0.0_f64; 3];
    let mut s = [0.0_f64; 3];
    let mut d = [0.0_f64; 4];
    for i in 0..(n - 1) {
        h[i] = xs[i + 1] - xs[i];
        s[i] = (ys[i + 1] - ys[i]) / h[i];
    }
    let p0 = s[0] * (1.0 + h[0] / (h[0] + h[1])) - s[1] * h[0] / (h[0] + h[1]);
    d[0] = if p0 * s[0] <= 0.0 {
        0.0
    } else if p0.abs() > 2.0 * s[0].abs() {
        2.0 * s[0]
    } else {
        p0
    };
    for i in 1..(n - 1) {
        let p_i = (s[i - 1] * h[i] + s[i] * h[i - 1]) / (h[i - 1] + h[i]);
        let min_s =
            f_min_mesa(f_min_mesa(s[i].abs(), s[i - 1].abs()), 0.5 * p_i.abs());
        d[i] = (fortran_sign1(s[i - 1]) + fortran_sign1(s[i])) * min_s;
    }
    let m = n - 1;
    let pn = s[m - 1] * (1.0 + h[m - 1] / (h[m - 1] + h[m - 2]))
        - s[m - 2] * h[m - 1] / (h[m - 1] + h[m - 2]);
    d[m] = if pn * s[m - 1] <= 0.0 {
        0.0
    } else if pn.abs() > 2.0 * s[m - 1].abs() {
        2.0 * s[m - 1]
    } else {
        pn
    };
    let c0 = ys[k];
    let c1 = d[k];
    let c2 = (3.0 * s[k] - 2.0 * d[k] - d[k + 1]) / h[k];
    let c3 = (d[k] + d[k + 1] - 2.0 * s[k]) / (h[k] * h[k]);
    let dx = x - xs[k];
    c0 + dx * (c1 + dx * (c2 + dx * c3))
}

/// Complete collection of Fabry et al. (2022) Roche-potential tables.
#[derive(Debug, Clone)]
pub struct RocheDeformationTables {
    /// Pressure distortion table $f_P(\log_{10} q, r / R_L)$.
    pub fp: RocheTable2D,
    /// Temperature distortion table $f_T(\log_{10} q, r / R_L)$.
    pub ft: RocheTable2D,
    /// Dimensionless moment-of-inertia table $i_{\mathrm{rot}} / (\tfrac{2}{3} r^2)$.
    pub irot: RocheTable2D,
    /// Dimensionless Roche potential table $\psi(\log_{10} q, r / R_L)$.
    pub psi: RocheTable2D,
}

static GLOBAL_ROCHE_TABLES: OnceLock<Result<RocheDeformationTables, String>> =
    OnceLock::new();

fn has_all_roche_files(dir: &Path) -> bool {
    dir.is_dir() && ROCHE_FILES.iter().all(|f| dir.join(f).is_file())
}

/// Resolves the `roche_data` directory from `SPYRES_DATA_DIR/roche_data` or
/// `MESA_DIR/data/roche_data`.
///
/// # Errors
/// Returns an explicit error naming all checked paths if none holds all four
/// required table files.
pub fn resolve_roche_data_dir() -> Result<PathBuf, String> {
    let mut checked = Vec::new();
    if let Some(root) = std::env::var_os("SPYRES_DATA_DIR") {
        let cand = PathBuf::from(root).join("roche_data");
        if has_all_roche_files(&cand) {
            return Ok(cand);
        }
        checked.push(cand);
    }
    if let Some(mesa) = std::env::var_os("MESA_DIR") {
        let cand = PathBuf::from(mesa).join("data").join("roche_data");
        if has_all_roche_files(&cand) {
            return Ok(cand);
        }
        checked.push(cand);
    }
    let list = if checked.is_empty() {
        "neither SPYRES_DATA_DIR nor MESA_DIR is set".to_owned()
    } else {
        checked
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(format!(
        "roche_data tables ({}) not found (checked: {list})",
        ROCHE_FILES.join(", ")
    ))
}

impl RocheDeformationTables {
    /// Loads the four Roche distortion tables from `roche_data_dir`.
    ///
    /// # Errors
    /// Returns an error if the directory or any of the four files is missing
    /// or fails to parse.
    pub fn from_dir(roche_data_dir: &Path) -> Result<Self, String> {
        if !roche_data_dir.is_dir() {
            return Err(format!(
                "roche_data directory not found at '{}'",
                roche_data_dir.display()
            ));
        }
        let load = |name: &str| -> Result<RocheTable2D, String> {
            let path = roche_data_dir.join(name);
            let text = fs::read_to_string(&path).map_err(|e| {
                format!("failed to read Roche table '{}': {e}", path.display())
            })?;
            RocheTable2D::parse_ascii(&text).map_err(|e| {
                format!("failed to parse Roche table '{}': {e}", path.display())
            })
        };
        Ok(Self {
            fp: load("fp_data.txt")?,
            ft: load("ft_data.txt")?,
            irot: load("irot_data.txt")?,
            psi: load("psi_data.txt")?,
        })
    }

    /// Returns the lazily initialized global [`RocheDeformationTables`].
    ///
    /// # Errors
    /// Returns an explicit error if `roche_data` cannot be resolved or parsed.
    pub fn global() -> Result<&'static Self, String> {
        GLOBAL_ROCHE_TABLES
            .get_or_init(|| {
                let dir = resolve_roche_data_dir()?;
                Self::from_dir(&dir)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Evaluates $f_P(\log_{10} q, a_r)$.
    #[must_use]
    pub fn eval_fp(&self, lq: f64, ar: f64) -> f64 {
        self.fp.eval(lq, ar)
    }

    /// Evaluates $f_T(\log_{10} q, a_r)$.
    #[must_use]
    pub fn eval_ft(&self, lq: f64, ar: f64) -> f64 {
        self.ft.eval(lq, ar)
    }

    /// Evaluates $i_{\mathrm{rot}} / (\tfrac{2}{3} r^2)$.
    #[must_use]
    pub fn eval_irot(&self, lq: f64, ar: f64) -> f64 {
        self.irot.eval(lq, ar)
    }

    /// Evaluates dimensionless Roche potential $\psi$, mapping `NaN` to `-9.0e99`.
    #[must_use]
    pub fn eval_psi(&self, lq: f64, ar: f64) -> f64 {
        let v = self.psi.eval(lq, ar);
        if v.is_nan() {
            -9.0e99
        } else {
            v
        }
    }

    /// Evaluates $(f_P, \partial f_P/\partial\ln r, f_T, \partial f_T/\partial\ln r)$
    /// (`roche_fp_ft`, `binary_roche_deformation.f90:236-290`).
    #[must_use]
    pub fn roche_fp_ft(&self, lq: f64, ar: f64) -> (f64, f64, f64, f64) {
        let fp = self.eval_fp(lq, ar);
        let ft = self.eval_ft(lq, ar);
        let d_fp_dlnr =
            (self.eval_fp(lq, ar + ROCHE_NUDGE) - fp) / ROCHE_NUDGE * ar;
        let d_ft_dlnr =
            (self.eval_ft(lq, ar + ROCHE_NUDGE) - ft) / ROCHE_NUDGE * ar;
        (fp, d_fp_dlnr, ft, d_ft_dlnr)
    }

    /// Evaluates $(f_P, f_T, r, r)$ matching
    /// `binary_roche_deformation.f90:288-289`.
    #[must_use]
    pub fn roche_fp_ft_with_radii(
        &self,
        lq: f64,
        ar: f64,
        r_cm: f64,
    ) -> (f64, f64, f64, f64) {
        let (fp, _, ft, _) = self.roche_fp_ft(lq, ar);
        (fp, ft, r_cm, r_cm)
    }

    /// Evaluates $i_{\mathrm{rot}}$ in $\mathrm{cm^2}$ at shell radius `r_cm`
    /// (`roche_irot`, `binary_roche_deformation.f90:292-336`).
    #[must_use]
    pub fn roche_irot(&self, lq: f64, ar: f64, r_cm: f64) -> f64 {
        let eval = self.eval_irot(lq, ar);
        let sph_moi = (2.0 / 3.0) * r_cm * r_cm;
        eval * sph_moi
    }
}

/// Synchronicity blending factor $f_{\mathrm{switch}} \in [0, 1]$
/// (`synchronicity`, `binary_roche_deformation.f90:368-415`).
#[must_use]
pub fn eval_synchronicity_switch(
    omega_in: f64,
    period_sec: f64,
    initial_period_sec: f64,
    f_sync_switch_from_rot_defor: f64,
    f_sync_switch_width: f64,
    f_sync_switch_lim: f64,
) -> f64 {
    let p = if period_sec <= 0.0 {
        initial_period_sec
    } else {
        period_sec
    };
    let omega_sync = 2.0 * PI / p;
    let omega = if omega_in.is_nan() {
        0.0
    } else if omega_in < 0.0 {
        omega_in.abs()
    } else {
        omega_in
    };
    let f_sync = omega / omega_sync;
    let f_sync = f_min_mesa(f_sync, 1.0 / f_sync);
    let neg_width =
        f64::from_bits(f_sync_switch_width.to_bits() ^ 0x8000_0000_0000_0000);
    let mut f_switch = 1.0
        / (1.0
            + spyres_math::exp(
                neg_width * (f_sync - f_sync_switch_from_rot_defor),
            ));
    if f_switch < f_sync_switch_lim {
        f_switch = 0.0;
    } else if 1.0 - f_switch < f_sync_switch_lim {
        f_switch = 1.0;
    }
    f_switch
}

/// Bound binary orbital state implementing [`TidalDeformation`] for one star.
#[derive(Debug, Clone)]
pub struct BinaryTidalDeformation {
    tables: &'static RocheDeformationTables,
    /// Log mass ratio $\log_{10}(M_{\mathrm{other}} / M_{\mathrm{this}})$.
    pub lq: f64,
    /// Roche-lobe radius $R_L$ of this component (`cm`).
    pub r_roche_cm: f64,
    /// Current orbital period (`s`).
    pub period_sec: f64,
    /// Fallback initial orbital period (`s`).
    pub initial_period_sec: f64,
    /// Synchronicity sigmoid midpoint (`f_sync_switch_from_rot_defor`).
    pub f_sync_switch_from_rot_defor: f64,
    /// Synchronicity sigmoid width (`f_sync_switch_width`).
    pub f_sync_switch_width: f64,
    /// Synchronicity sigmoid cutoff (`f_sync_switch_lim`).
    pub f_sync_switch_lim: f64,
}

impl BinaryTidalDeformation {
    /// Builds a [`BinaryTidalDeformation`] handle using global tables.
    ///
    /// # Errors
    /// Returns an error if Roche tables cannot be loaded or masses/period are
    /// invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m_this_g: f64,
        m_other_g: f64,
        separation_cm: f64,
        rl_this_cm: f64,
        period_sec: f64,
        initial_period_in_days: f64,
        f_sync_switch_from_rot_defor: f64,
        f_sync_switch_width: f64,
        f_sync_switch_lim: f64,
    ) -> Result<Arc<dyn TidalDeformation>, String> {
        let tables = RocheDeformationTables::global()?;
        let initial_period_sec = initial_period_in_days * SECDAY;
        let m1 = if m_this_g <= 0.0 {
            return Err(format!("invalid m_this_g={m_this_g}"));
        } else {
            m_this_g
        };
        let m2 = if m_other_g <= 0.0 {
            return Err(format!("invalid m_other_g={m_other_g}"));
        } else {
            m_other_g
        };
        let a = if separation_cm <= 0.0 {
            let p_init = initial_period_in_days * 86_400.0;
            spyres_math::pow(
                STANDARD_CGRAV * (m1 + m2) * (p_init * p_init)
                    / (4.0 * (PI * PI)),
                ONE_THIRD,
            )
        } else {
            separation_cm
        };
        let r_roche_cm = if rl_this_cm <= 0.0 {
            eval_rlobe(m1, m2, a)
                .map_err(|e: BinaryKernelError| e.to_string())?
        } else {
            rl_this_cm
        };
        let _ = MSUN;
        let lq = spyres_math::log10(m2 / m1);
        Ok(Arc::new(Self {
            tables,
            lq,
            r_roche_cm,
            period_sec,
            initial_period_sec,
            f_sync_switch_from_rot_defor,
            f_sync_switch_width,
            f_sync_switch_lim,
        }))
    }
}

impl TidalDeformation for BinaryTidalDeformation {
    fn tidal_frac(&self, _k: usize, omega: f64) -> f64 {
        eval_synchronicity_switch(
            omega,
            self.period_sec,
            self.initial_period_sec,
            self.f_sync_switch_from_rot_defor,
            self.f_sync_switch_width,
            self.f_sync_switch_lim,
        )
    }

    fn tidal_fp_ft(&self, r_cm: f64) -> (f64, f64, f64, f64) {
        let ar = r_cm / self.r_roche_cm;
        self.tables.roche_fp_ft_with_radii(self.lq, ar, r_cm)
    }

    fn tidal_irot(&self, r_cm: f64) -> f64 {
        let ar = r_cm / self.r_roche_cm;
        self.tables.roche_irot(self.lq, ar, r_cm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_binary::physics::roche_deformation::{
        eval_synchronicity_switch as ref_sync,
        RocheDeformationTables as RefTables,
    };
    use spyres_next_star::rotation::{
        blend_tidal, RotationControls, RotationInfo,
    };

    #[test]
    fn roche_tables_match_legacy_oracle_bit_for_bit() {
        let mesa = resolve_roche_data_dir().expect("roche_data dir");
        let ours = RocheDeformationTables::from_dir(&mesa).expect("load ours");
        let legacy = RefTables::from_dir(&mesa).expect("load legacy");
        for lq in [-1.5, -0.5, 0.0, 0.5, 1.5] {
            for ar in [0.05, 0.25, 0.5, 0.75, 0.9, 0.98] {
                let (fp1, _, ft1, _) = ours.roche_fp_ft(lq, ar);
                let (fp0, _, ft0, _) = legacy.roche_fp_ft(lq, ar);
                assert_eq!(fp1.to_bits(), fp0.to_bits(), "fp lq={lq} ar={ar}");
                assert_eq!(ft1.to_bits(), ft0.to_bits(), "ft lq={lq} ar={ar}");
                let ir1 = ours.roche_irot(lq, ar, 1.0e11);
                let (ir0, _) = legacy.roche_irot(lq, ar, 1.0e11);
                assert_eq!(ir1.to_bits(), ir0.to_bits(), "ir lq={lq} ar={ar}");
                let psi1 = ours.eval_psi(lq, ar);
                let psi0 = legacy.eval_psi(lq, ar);
                assert_eq!(
                    psi1.to_bits(),
                    psi0.to_bits(),
                    "psi lq={lq} ar={ar}"
                );
            }
        }
        let period = 1.2 * SECDAY;
        let omega_sync = 2.0 * PI / period;
        for f in [0.0, 0.3, 0.75, 0.8, 0.9, 1.0, 1.2, 2.0] {
            let om = f * omega_sync;
            let s1 =
                eval_synchronicity_switch(om, period, period, 0.8, 0.1, 0.01);
            let s0 = ref_sync(om, period, 0.8, 0.1, 0.01);
            assert_eq!(s1.to_bits(), s0.to_bits(), "sync f={f}");
        }
    }

    #[test]
    fn tidal_blend_matches_single_at_zero_and_tidal_at_one() {
        struct FixedTidal(f64);
        impl TidalDeformation for FixedTidal {
            fn tidal_frac(&self, _k: usize, _omega: f64) -> f64 {
                self.0
            }
            fn tidal_fp_ft(&self, r_cm: f64) -> (f64, f64, f64, f64) {
                (0.91, 0.97, r_cm, r_cm)
            }
            fn tidal_irot(&self, r_cm: f64) -> f64 {
                0.75 * r_cm * r_cm
            }
        }
        let c = RotationControls::default();
        let r = [1.0e11];
        let m = [1.0e34];
        let j = [1.0e19];
        let g = STANDARD_CGRAV;
        let base =
            RotationInfo::form::<spyres_next_num::Exact>(&r, &m, &j, g, &c);
        let z = RotationInfo::form_with_tidal::<spyres_next_num::Exact>(
            &r,
            &m,
            &j,
            g,
            &c,
            Some(&FixedTidal(0.0)),
        );
        assert_eq!(z.fp[0].to_bits(), base.fp[0].to_bits());
        assert_eq!(z.ft[0].to_bits(), base.ft[0].to_bits());
        assert_eq!(z.i_rot[0].to_bits(), base.i_rot[0].to_bits());
        let o = RotationInfo::form_with_tidal::<spyres_next_num::Exact>(
            &r,
            &m,
            &j,
            g,
            &c,
            Some(&FixedTidal(1.0)),
        );
        assert_eq!(o.fp[0].to_bits(), 0.91_f64.to_bits());
        assert_eq!(o.ft[0].to_bits(), 0.97_f64.to_bits());
        assert_eq!(o.i_rot[0].to_bits(), (0.75 * 1.0e22_f64).to_bits());
        let h = RotationInfo::form_with_tidal::<spyres_next_num::Exact>(
            &r,
            &m,
            &j,
            g,
            &c,
            Some(&FixedTidal(0.4)),
        );
        assert_eq!(
            h.fp[0].to_bits(),
            blend_tidal(base.fp[0], 0.91, 0.4).to_bits()
        );
        assert_eq!(
            h.ft[0].to_bits(),
            blend_tidal(base.ft[0], 0.97, 0.4).to_bits()
        );
    }

    #[test]
    fn resolve_roche_data_dir_or_from_dir_errors_explicitly() {
        let err = RocheDeformationTables::from_dir(Path::new(
            "/tmp/definitely_missing_roche_dir_spyres",
        ))
        .expect_err("missing dir must fail loudly");
        assert!(err.contains("roche_data directory not found"), "{err}");
    }
}
