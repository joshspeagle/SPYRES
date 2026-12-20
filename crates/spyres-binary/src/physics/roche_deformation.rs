// SPDX-License-Identifier: GPL-3.0-or-later
//! Roche-potential tidal distortion tables $(f_P, f_T, i_{\mathrm{rot}}, \psi)$
//! and synchronicity blending switch for binary stars (`use_tidal_deformation`).
//!
//! Corresponds to `binary/private/binary_roche_deformation.f90` (Fabry,
//! Marchant & Sana 2022, A&A 661, A123), interpolating 2D piecewise-monotonic
//! Steffen cubic splines over $\log_{10}(M_{\mathrm{other}}/M_{\mathrm{this}})$
//! and fractional Roche-lobe radius $a_r = r / R_L$ from
//! `$MESA_DIR/data/roche_data/{fp,ft,irot,psi}_data.txt`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spyres_const::{MSUN, ONE_THIRD, PI, SECDAY, STANDARD_CGRAV};
use spyres_star::{
    StarError, TidalDeformationHandle, TidalDeformationHook,
    TidalShellDeformation,
};
use spyres_utils::resolve_mesa_test_inputs_dir;

use crate::physics::orbit::eval_rlobe;
use crate::system::system::BinarySystem;

/// Finite-difference step $\Delta(r / R_L) = 10^{-4}$ used for logarithmic
/// radius derivatives (`nudge` in `binary_roche_deformation.f90:43`).
pub const ROCHE_NUDGE: f64 = 1.0e-4;

/// 2D rectilinear grid table loaded from `$MESA_DIR/data/roche_data/*_data.txt`.
#[derive(Debug, Clone)]
pub struct RocheTable2D {
    /// Grid coordinates $x_i = \log_{10}(M_{\mathrm{other}} / M_{\mathrm{this}})$.
    pub xs: Vec<f64>,
    /// Grid coordinates $y_j = r / R_L$.
    pub ys: Vec<f64>,
    /// Row-major table values `values[i * ny + j]` of length `xs.len() * ys.len()`.
    pub values: Vec<f64>,
}

impl RocheTable2D {
    /// Parses a single MESA `roche_data/*_data.txt` file (`setup_interpolator`
    /// in `binary_roche_deformation.f90:89-129`).
    pub fn parse_ascii(text: &str) -> Result<Self, StarError> {
        let mut tokens = text.split_whitespace();
        let nx_tok = tokens.next().ok_or_else(|| {
            StarError::IoError(String::from("empty Roche deformation table"))
        })?;
        let nx: usize = nx_tok.parse().map_err(|e| {
            StarError::IoError(format!(
                "invalid nx '{nx_tok}' in Roche table: {e}"
            ))
        })?;
        if nx < 2 {
            return Err(StarError::IoError(format!(
                "invalid nx={nx} in Roche table (must be >= 2)"
            )));
        }
        let mut xs = Vec::with_capacity(nx);
        for _ in 0..nx {
            let tok = tokens.next().ok_or_else(|| {
                StarError::IoError(String::from(
                    "truncated x-grid in Roche table",
                ))
            })?;
            xs.push(parse_float_token(tok)?);
        }
        for i in 0..(nx - 1) {
            if xs[i]
                .partial_cmp(&xs[i + 1])
                .is_none_or(|ord| ord != std::cmp::Ordering::Less)
            {
                return Err(StarError::IoError(format!(
                    "non-ascending x-grid in Roche table at index {i}: {} >= {}",
                    xs[i],
                    xs[i + 1]
                )));
            }
        }
        let ny_tok = tokens.next().ok_or_else(|| {
            StarError::IoError(String::from("missing ny in Roche table"))
        })?;
        let ny: usize = ny_tok.parse().map_err(|e| {
            StarError::IoError(format!(
                "invalid ny '{ny_tok}' in Roche table: {e}"
            ))
        })?;
        if ny < 2 {
            return Err(StarError::IoError(format!(
                "invalid ny={ny} in Roche table (must be >= 2)"
            )));
        }
        let mut ys = Vec::with_capacity(ny);
        for _ in 0..ny {
            let tok = tokens.next().ok_or_else(|| {
                StarError::IoError(String::from(
                    "truncated y-grid in Roche table",
                ))
            })?;
            ys.push(parse_float_token(tok)?);
        }
        for i in 0..(ny - 1) {
            if ys[i]
                .partial_cmp(&ys[i + 1])
                .is_none_or(|ord| ord != std::cmp::Ordering::Less)
            {
                return Err(StarError::IoError(format!(
                    "non-ascending y-grid in Roche table at index {i}: {} >= {}",
                    ys[i],
                    ys[i + 1]
                )));
            }
        }
        let mut values = Vec::with_capacity(nx * ny);
        for _ in 0..(nx * ny) {
            let tok = tokens.next().ok_or_else(|| {
                StarError::IoError(String::from(
                    "truncated values grid in Roche table",
                ))
            })?;
            values.push(parse_float_token(tok)?);
        }
        Ok(Self { xs, ys, values })
    }

    /// Evaluates the 2D Steffen piecewise-monotonic cubic interpolant at
    /// `(lq, ar_in)` with upstream `do_evbipm_db` bounds checking
    /// (`interp_2d/private/bipm_db.f90:51-118`, requiring
    /// `xs[0] <= lq < xs[nx - 1]` and `ys[0] <= ar_in < ys[ny - 1]`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if grid dimensions are `< 2` or the
    /// query coordinates fall outside the half-open table bounds (matching
    /// `do_evbipm_db` `ierr = -1`).
    pub fn eval_bipm(&self, lq: f64, ar_in: f64) -> Result<f64, StarError> {
        let (nx, ny) = (self.xs.len(), self.ys.len());
        if nx < 2 || ny < 2 {
            return Err(StarError::InvalidInput(format!(
                "do_evbipm_db: invalid Roche grid dimensions ({nx} x {ny})"
            )));
        }
        // `bipm_db.f90:77-86`: `binary_search` + `if (ix < 1 .or. ix >= nx)`
        // returns `ierr = -1` when out of bounds or non-finite (`NaN` checks).
        if !(lq >= self.xs[0] && lq < self.xs[nx - 1]) {
            return Err(StarError::InvalidInput(format!(
                "do_evbipm_db: lq={lq} out of bounds [{}, {})",
                self.xs[0],
                self.xs[nx - 1]
            )));
        }
        if !(ar_in >= self.ys[0] && ar_in < self.ys[ny - 1]) {
            return Err(StarError::InvalidInput(format!(
                "do_evbipm_db: ar={ar_in} out of bounds [{}, {})",
                self.ys[0],
                self.ys[ny - 1]
            )));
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

    /// Evaluates the 2D Steffen interpolant matching `eval_{fp,ft,irot,psi}`
    /// (`binary/private/binary_roche_deformation.f90:133-197`), clamping only
    /// `ar_in >= ys[ny - 1]` to `ys[ny - 1] - 2 * ROCHE_NUDGE` and propagating
    /// `NaN` when out of bounds in `lq` or below `ys[0]`.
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

fn parse_float_token(tok: &str) -> Result<f64, StarError> {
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
    tok.parse::<f64>().map_err(|e| {
        StarError::IoError(format!("invalid float '{tok}' in Roche table: {e}"))
    })
}

fn fortran_sign1(v: f64) -> f64 {
    // `libinterp_1d.a` (`__interp_1d_pm_MOD_mk_pmcub4+0x5a6..0x608` at
    // `0x1f66..0x1fc8`): returns `+1.0` when `v == 0.0` (ordered), otherwise
    // copies the sign bit of `v` onto `1.0` (`dsign(1d0, v)`).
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
        let dx = x - xs[0];
        return ys[0] + dx * s0;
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
        // `libinterp_1d.a` (`__interp_1d_pm_MOD_mk_pmcub4+0x5bf,0x5d4` at
        // `0x1f7f`, `0x1f94`): `min(abs(s(i-1)), abs(s(i)), 0.5*abs(p(i)))`
        // lowers to `minsd` with `abs(s(i))` as initial `dst`, preserving `NaN`
        // propagation rather than Rust's `f64::min` (`minNum`).
        let min_s = spyres_autodiff::f_min_mesa(
            spyres_autodiff::f_min_mesa(s[i].abs(), s[i - 1].abs()),
            0.5 * p_i.abs(),
        );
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

fn resolve_roche_data_dir_from(mesa_root: &Path) -> Result<PathBuf, StarError> {
    let dir = mesa_root.join("data").join("roche_data");
    if !dir.is_dir() {
        return Err(StarError::IoError(format!(
            "roche_data directory not found at '{}' (set MESA_DIR or run \
             `spyres data fetch --include-test-inputs`)",
            dir.display()
        )));
    }
    Ok(dir)
}

fn resolve_roche_data_dir() -> Result<PathBuf, StarError> {
    resolve_roche_data_dir_from(&resolve_mesa_test_inputs_dir())
}

/// Resolves the Roche distortion table directory from an explicit
/// `roche_data_dir`, else `<mesa_root>/data/roche_data`, else the single-root
/// [`resolve_mesa_test_inputs_dir`] fallback (`#1841`).
pub fn resolve_roche_data_dir_with(
    roche_data_dir: Option<&Path>,
    mesa_root: Option<&Path>,
) -> Result<PathBuf, StarError> {
    if let Some(dir) = roche_data_dir {
        if !dir.is_dir() {
            return Err(StarError::IoError(format!(
                "roche_data directory not found at '{}'",
                dir.display()
            )));
        }
        return Ok(dir.to_path_buf());
    }
    if let Some(root) = mesa_root {
        return resolve_roche_data_dir_from(root);
    }
    resolve_roche_data_dir()
}

impl RocheDeformationTables {
    /// Loads the four Roche distortion tables from `roche_data_dir`.
    pub fn from_dir(roche_data_dir: &Path) -> Result<Self, StarError> {
        if !roche_data_dir.is_dir() {
            return Err(StarError::IoError(format!(
                "roche_data directory not found at '{}'",
                roche_data_dir.display()
            )));
        }
        let load = |name: &str| -> Result<RocheTable2D, StarError> {
            let path = roche_data_dir.join(name);
            let text = fs::read_to_string(&path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to read Roche table '{}': {e}",
                    path.display()
                ))
            })?;
            RocheTable2D::parse_ascii(&text).map_err(|e| {
                StarError::IoError(format!(
                    "failed to parse Roche table '{}': {e}",
                    path.display()
                ))
            })
        };
        Ok(Self {
            fp: load("fp_data.txt")?,
            ft: load("ft_data.txt")?,
            irot: load("irot_data.txt")?,
            psi: load("psi_data.txt")?,
        })
    }

    /// Returns the lazily initialized global [`RocheDeformationTables`],
    /// loaded from `data/roche_data` under [`resolve_mesa_test_inputs_dir`].
    pub fn global() -> Result<&'static Self, StarError> {
        let res = GLOBAL_ROCHE_TABLES.get_or_init(|| {
            let dir = resolve_roche_data_dir().map_err(|e| e.to_string())?;
            Self::from_dir(&dir).map_err(|e| e.to_string())
        });
        res.as_ref().map_err(|msg| StarError::IoError(msg.clone()))
    }

    /// Evaluates $f_P(\log_{10} q, a_r)$ (`eval_fp` in `binary_roche_deformation.f90:133-146`).
    #[must_use]
    pub fn eval_fp(&self, lq: f64, ar: f64) -> f64 {
        self.fp.eval(lq, ar)
    }

    /// Evaluates $f_T(\log_{10} q, a_r)$ (`eval_ft` in `binary_roche_deformation.f90:148-162`).
    #[must_use]
    pub fn eval_ft(&self, lq: f64, ar: f64) -> f64 {
        self.ft.eval(lq, ar)
    }

    /// Evaluates $i_{\mathrm{rot}} / (\tfrac{2}{3} r^2)$ (`eval_irot` in `binary_roche_deformation.f90:164-179`).
    #[must_use]
    pub fn eval_irot(&self, lq: f64, ar: f64) -> f64 {
        self.irot.eval(lq, ar)
    }

    /// Evaluates dimensionless Roche potential $\psi(\log_{10} q, a_r)$, mapping
    /// `NaN` values to `-9.0e99` (`roche_psi` in `binary_roche_deformation.f90:228-232`).
    #[must_use]
    pub fn eval_psi(&self, lq: f64, ar: f64) -> f64 {
        let v = self.psi.eval(lq, ar);
        if v.is_nan() {
            -9.0e99
        } else {
            v
        }
    }

    /// Evaluates raw `eval_psi` (`binary/private/binary_roche_deformation.f90:181-197`)
    /// without the `roche_psi` `-9.0e99` replacement on `NaN`.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `(lq, ar)` falls outside table bounds
    /// after applying the `ar >= ys[ny - 1]` nudge clamp.
    pub fn eval_psi_checked(&self, lq: f64, ar: f64) -> Result<f64, StarError> {
        let ny = self.psi.ys.len();
        let clamped_ar = if ny >= 2 && ar >= self.psi.ys[ny - 1] {
            self.psi.ys[ny - 1] - 2.0 * ROCHE_NUDGE
        } else {
            ar
        };
        self.psi.eval_bipm(lq, clamped_ar)
    }

    /// Evaluates $(f_P, \partial f_P/\partial\ln r, f_T, \partial f_T/\partial\ln r)$
    /// (`roche_fp_ft` in `binary_roche_deformation.f90:236-290`).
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

    /// Evaluates $(f_P, \partial f_P/\partial\ln r, f_T, \partial f_T/\partial\ln r, r_{\mathrm{polar}}, r_{\mathrm{equatorial}})$
    /// with $(r_{\mathrm{polar}}, r_{\mathrm{equatorial}}) = (r, r)$ matching
    /// `binary/private/binary_roche_deformation.f90:288-289` (`Refs #788`).
    #[must_use]
    pub fn roche_fp_ft_with_radii(
        &self,
        lq: f64,
        ar: f64,
        r_cm: f64,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let (fp, d_fp_dlnr, ft, d_ft_dlnr) = self.roche_fp_ft(lq, ar);
        (fp, d_fp_dlnr, ft, d_ft_dlnr, r_cm, r_cm)
    }

    /// Evaluates $(i_{\mathrm{rot}}, \partial i_{\mathrm{rot}}/\partial\ln r)$ in
    /// $\mathrm{cm^2}$ at shell radius `r_cm` (`roche_irot` in `binary_roche_deformation.f90:292-336`).
    #[must_use]
    pub fn roche_irot(&self, lq: f64, ar: f64, r_cm: f64) -> (f64, f64) {
        let eval = self.eval_irot(lq, ar);
        let d_eval_d_ar =
            (self.eval_irot(lq, ar + ROCHE_NUDGE) - eval) / ROCHE_NUDGE;
        let sph_moi = (2.0 / 3.0) * r_cm * r_cm;
        let i_rot = eval * sph_moi;
        let d_irot_dlnr = sph_moi * (ar * d_eval_d_ar + 2.0 * eval);
        (i_rot, d_irot_dlnr)
    }
}

/// Identifies `(this_star, other_star)` (`1`-based) in `bin` matching
/// `assign_stars` (`binary/private/binary_roche_deformation.f90:338-361`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `star_id` does not match an active
/// component (`1` or `2` with `point_mass_i != star_id`).
pub fn assign_stars(
    bin: &BinarySystem,
    star_id: usize,
) -> Result<(usize, usize), StarError> {
    if star_id == 1 && bin.point_mass_i != 1 {
        Ok((1, 2))
    } else if star_id == 2 && bin.point_mass_i != 2 {
        Ok((2, 1))
    } else {
        Err(StarError::InvalidInput(format!(
            "assign_stars: binary star component id={star_id} not active \
             (point_mass_i={}; binary/private/binary_roche_deformation.f90:351-359)",
            bin.point_mass_i
        )))
    }
}

/// Upstream `roche_psi` (`binary/private/binary_roche_deformation.f90:199-234`)
/// leaves `this_star` and `other_star` uninitialized because `assign_stars` is
/// omitted (`:207, 216-219`, `#169`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] documenting the upstream
/// uninitialized-index bug.
pub fn roche_psi(
    _bin: &BinarySystem,
    _star_id: usize,
    _r_cm: f64,
) -> Result<f64, StarError> {
    Err(StarError::InvalidInput(String::from(
        "roche_psi reads uninitialized this_star/other_star indices because \
         assign_stars is omitted (binary/private/binary_roche_deformation.f90:207, 216-219)",
    )))
}

/// Evaluates the synchronicity blending factor $f_{\mathrm{switch}}$
/// (`synchronicity` in `binary/private/binary_roche_deformation.f90:368-415`).
#[must_use]
pub fn eval_synchronicity_switch(
    omega_in: f64,
    period_sec: f64,
    f_sync_switch_from_rot_defor: f64,
    f_sync_switch_width: f64,
    f_sync_switch_lim: f64,
) -> f64 {
    eval_synchronicity_switch_raw(
        omega_in,
        period_sec,
        period_sec,
        f_sync_switch_from_rot_defor,
        f_sync_switch_width,
        f_sync_switch_lim,
    )
}

#[inline]
fn eval_synchronicity_switch_raw(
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
    let f_sync = spyres_math::f_div_mesa(omega, omega_sync);
    let f_sync = spyres_autodiff::f_min_mesa(
        f_sync,
        spyres_math::f_div_mesa(1.0, f_sync),
    );
    let neg_width =
        f64::from_bits(f_sync_switch_width.to_bits() ^ 0x8000_0000_0000_0000);
    let mut f_switch = spyres_math::f_div_mesa(
        1.0,
        spyres_math::f_add_mesa(
            1.0,
            spyres_math::exp(spyres_math::f_mul_mesa(
                neg_width,
                spyres_math::f_sub_mesa(f_sync, f_sync_switch_from_rot_defor),
            )),
        ),
    );
    if f_switch < f_sync_switch_lim {
        f_switch = 0.0;
    } else if 1.0 - f_switch < f_sync_switch_lim {
        f_switch = 1.0;
    }
    f_switch
}

/// Evaluates `synchronicity` (`binary/private/binary_roche_deformation.f90:368-415`)
/// with `initial_period_in_days * secyer` fallback, optional
/// `use_other_tidal_deformation_switch_function` callback, and the `k == 1`
/// `NaN` failure check (`:410-413`).
///
/// # Errors
/// Returns [`StarError`] from the custom switch callback (defaulting to
/// [`crate::other::tidal_deformation_switch_function::null_other_tidal_deformation_switch_function`])
/// or if `f_switch` is `NaN` when `k == 1`.
pub fn synchronicity(
    bin: &BinarySystem,
    star_id: usize,
    k: usize,
    omega_in: f64,
    other_switch: Option<
        &mut dyn FnMut(usize, usize, f64) -> Result<f64, StarError>,
    >,
) -> Result<f64, StarError> {
    let _ = assign_stars(bin, star_id)?;
    let ctrl = &bin.controls;
    if ctrl.use_other_tidal_deformation_switch_function {
        return match other_switch {
            Some(cb) => cb(star_id, k, omega_in),
            None => crate::other::tidal_deformation_switch_function::null_other_tidal_deformation_switch_function(
                star_id, k, omega_in,
            ),
        };
    }
    let f_switch = eval_synchronicity_switch_raw(
        omega_in,
        bin.period,
        ctrl.initial_period_in_days * SECDAY,
        ctrl.f_sync_switch_from_rot_defor,
        ctrl.f_sync_switch_width,
        ctrl.f_sync_switch_lim,
    );
    if f_switch.is_nan() && k == 1 {
        return Err(StarError::InvalidInput(String::from(
            "error in synchronicity (f_switch is NaN at k = 1; \
             binary/private/binary_roche_deformation.f90:410-413)",
        )));
    }
    Ok(f_switch)
}

#[derive(Debug, Clone)]
enum RocheTablesRef {
    Global(&'static RocheDeformationTables),
    Owned(Arc<RocheDeformationTables>),
}

impl RocheTablesRef {
    fn as_ref(&self) -> &RocheDeformationTables {
        match self {
            Self::Global(t) => t,
            Self::Owned(t) => t.as_ref(),
        }
    }
}

/// Binary orbital parameters bound to a stellar component for [`TidalDeformationHook`].
#[derive(Debug, Clone)]
pub struct BinaryTidalDeformationHook {
    tables: RocheTablesRef,
    /// Log mass ratio $\log_{10}(M_{\mathrm{other}} / M_{\mathrm{this}})$.
    pub lq: f64,
    /// Roche-lobe radius $R_L$ of this star in $\mathrm{cm}$.
    pub r_roche_cm: f64,
    /// Orbital period $P$ in $\mathrm{s}$ (or `initial_period_in_days * SECDAY` if `<= 0`).
    pub period_sec: f64,
    /// Fallback `initial_period_in_days * SECDAY` (`binary_roche_deformation.f90:390`).
    pub initial_period_sec: f64,
    /// Synchronicity sigmoid midpoint (`f_sync_switch_from_rot_defor`, default `0.8`).
    pub f_sync_switch_from_rot_defor: f64,
    /// Synchronicity sigmoid width (`f_sync_switch_width`, default `0.1`).
    pub f_sync_switch_width: f64,
    /// Synchronicity sigmoid cutoff threshold (`f_sync_switch_lim`, default `0.01`).
    pub f_sync_switch_lim: f64,
}

impl BinaryTidalDeformationHook {
    /// Constructs a [`TidalDeformationHandle`] using direct orbital state values.
    pub fn new_handle(
        m_this_g: f64,
        m_other_g: f64,
        separation_cm: f64,
        rl_this_cm: f64,
        period_sec: f64,
        f_sync_switch_from_rot_defor: f64,
        f_sync_switch_width: f64,
        f_sync_switch_lim: f64,
    ) -> Result<TidalDeformationHandle, StarError> {
        Self::new_handle_with_fallbacks(
            m_this_g,
            m_other_g,
            separation_cm,
            rl_this_cm,
            period_sec,
            m_this_g / MSUN,
            m_other_g / MSUN,
            period_sec / SECDAY,
            f_sync_switch_from_rot_defor,
            f_sync_switch_width,
            f_sync_switch_lim,
        )
    }

    /// Constructs a [`TidalDeformationHandle`] with explicit upstream MESA
    /// control fallbacks for unset binary-level `m`, `a`, `rl`, and `period`
    /// (`binary/private/binary_roche_deformation.f90:272-276, 389-390`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_handle_with_fallbacks(
        m_this_g: f64,
        m_other_g: f64,
        separation_cm: f64,
        rl_this_cm: f64,
        period_sec: f64,
        m_this_ctrl_msun: f64,
        m_other_ctrl_msun: f64,
        initial_period_in_days: f64,
        f_sync_switch_from_rot_defor: f64,
        f_sync_switch_width: f64,
        f_sync_switch_lim: f64,
    ) -> Result<TidalDeformationHandle, StarError> {
        Self::new_handle_with_fallbacks_and_dir(
            m_this_g,
            m_other_g,
            separation_cm,
            rl_this_cm,
            period_sec,
            m_this_ctrl_msun,
            m_other_ctrl_msun,
            initial_period_in_days,
            f_sync_switch_from_rot_defor,
            f_sync_switch_width,
            f_sync_switch_lim,
            None,
        )
    }

    /// Variant of [`Self::new_handle_with_fallbacks`] loading tables from an
    /// explicit `roche_data_dir` when supplied, avoiding ambient env lookups
    /// (`#1841`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_handle_with_fallbacks_and_dir(
        m_this_g: f64,
        m_other_g: f64,
        separation_cm: f64,
        rl_this_cm: f64,
        period_sec: f64,
        m_this_ctrl_msun: f64,
        m_other_ctrl_msun: f64,
        initial_period_in_days: f64,
        f_sync_switch_from_rot_defor: f64,
        f_sync_switch_width: f64,
        f_sync_switch_lim: f64,
        roche_data_dir: Option<&Path>,
    ) -> Result<TidalDeformationHandle, StarError> {
        let tables = match roche_data_dir {
            Some(dir) => {
                RocheTablesRef::Owned(Arc::new(RocheDeformationTables::from_dir(dir)?))
            }
            None => RocheTablesRef::Global(RocheDeformationTables::global()?),
        };
        let initial_period_sec = initial_period_in_days * SECDAY;
        let m1 = if m_this_g <= 0.0 {
            m_this_ctrl_msun * MSUN
        } else {
            m_this_g
        };
        let m2 = if m_other_g <= 0.0 {
            m_other_ctrl_msun * MSUN
        } else {
            m_other_g
        };
        let a = if separation_cm <= 0.0 {
            let p_init = initial_period_in_days * 86400.0;
            spyres_math::pow(
                STANDARD_CGRAV * (m1 + m2) * spyres_math::pow(p_init, 2.0)
                    / (4.0 * (PI * PI)),
                ONE_THIRD,
            )
        } else {
            separation_cm
        };
        let r_roche_cm = if rl_this_cm <= 0.0 {
            eval_rlobe(m1, m2, a)
        } else {
            rl_this_cm
        };
        let lq = spyres_math::log10(m2 / m1);
        Ok(TidalDeformationHandle(Arc::new(Self {
            tables,
            lq,
            r_roche_cm,
            period_sec,
            initial_period_sec,
            f_sync_switch_from_rot_defor,
            f_sync_switch_width,
            f_sync_switch_lim,
        })))
    }
}

impl TidalDeformationHook for BinaryTidalDeformationHook {
    fn eval_shell(
        &self,
        _k: usize,
        r_cm: f64,
        omega: f64,
    ) -> TidalShellDeformation {
        let tables = self.tables.as_ref();
        let ar = r_cm / self.r_roche_cm;
        let (fp, d_fp_dlnr, ft, d_ft_dlnr, _r_polar, _r_equatorial) =
            tables.roche_fp_ft_with_radii(self.lq, ar, r_cm);
        let (i_rot, d_irot_dlnr) = tables.roche_irot(self.lq, ar, r_cm);
        let f_switch = eval_synchronicity_switch_raw(
            omega,
            self.period_sec,
            self.initial_period_sec,
            self.f_sync_switch_from_rot_defor,
            self.f_sync_switch_width,
            self.f_sync_switch_lim,
        );
        TidalShellDeformation {
            fp,
            d_fp_dlnr,
            ft,
            d_ft_dlnr,
            i_rot,
            d_irot_dlnr,
            f_switch,
        }
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/physics_roche_deformation.rs"]
mod tests;
