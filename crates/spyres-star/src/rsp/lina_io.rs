// SPDX-License-Identifier: GPL-3.0-or-later
//! Complex arithmetic helper (`Cpx`) and ASCII log writers (`LINA_period_growth.data`,
//! `LINA_work*.data`, `LINA_eigen*.data`) for `do_LINA` (`star/private/rsp_lina.f90:1010-1166`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::controls::StarError;
use crate::rsp::grid::RspEnvGrid;

/// Minimal double-precision complex scalar for `LINA` eigenfunction post-processing.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Cpx {
    pub re: f64,
    pub im: f64,
}

impl Cpx {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex modulus via `spyres_math::libm_hypot`, matching glibc `cabs`
    /// (`__hypot_finite`) called by upstream `abs(complex)`
    /// (`star/private/rsp_lina.f90:1029,1039,1071,1138-1141`, `#823`, `#198`).
    pub fn abs(self) -> f64 {
        spyres_math::libm_hypot(self.re, self.im)
    }

    pub fn arg(self) -> f64 {
        spyres_math::atan2(self.im, self.re)
    }

    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    /// Complex-by-real product matching GCC `-fcx-fortran-rules` lowering
    /// (`r * z`, keeping `(r, 0)` zero cross-terms for signed-zero parity).
    pub fn mul_real(self, r: f64) -> Self {
        Self {
            re: r * self.re - self.im * 0.0,
            im: self.re * 0.0 + r * self.im,
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    /// Complex-by-real quotient (`z / r`) using GCC `-fcx-fortran-rules`
    /// Smith lowering with `rhs_im = 0` (`star/private/rsp_lina.f90:1010,1019,1118`).
    pub fn div_real(self, r: f64) -> Self {
        let ratio = 0.0 / r;
        let div = r + ratio * 0.0;
        let tr = self.re + self.im * ratio;
        let ti = self.im - self.re * ratio;
        Self {
            re: tr / div,
            im: ti / div,
        }
    }

    /// Real-by-complex quotient (`r / rhs`) using GCC `-fcx-fortran-rules`
    /// Smith lowering with `lhs_im = 0` (`star/private/rsp_lina.f90:990`).
    pub fn real_div(r: f64, rhs: Self) -> Self {
        if rhs.re.abs() < rhs.im.abs() {
            let ratio = rhs.re / rhs.im;
            let div = rhs.im + rhs.re * ratio;
            let tr = r * ratio + 0.0;
            let ti = ratio * 0.0 - r;
            Self {
                re: tr / div,
                im: ti / div,
            }
        } else {
            let ratio = rhs.im / rhs.re;
            let div = rhs.re + rhs.im * ratio;
            let tr = r + ratio * 0.0;
            let ti = 0.0 - r * ratio;
            Self {
                re: tr / div,
                im: ti / div,
            }
        }
    }

    pub fn conj_mul_imag(self, rhs: Self) -> f64 {
        self.re * rhs.im - self.im * rhs.re
    }
}

/// Writes `LINA_period_growth.data` (`star/private/rsp_build.f90:234-245`).
pub(crate) fn write_lina_summary(
    dir: &Path,
    periods_sec: &[f64],
    growth_rates: &[f64],
) -> Result<(), StarError> {
    fs::create_dir_all(dir).map_err(|e| {
        StarError::IoError(format!("create_dir_all {}: {e}", dir.display()))
    })?;
    let mut s = String::new();
    for (idx, (&p_s, &g)) in
        periods_sec.iter().zip(growth_rates.iter()).enumerate()
    {
        let _ = writeln!(s, "{idx:3}  {:16.5E}{:16.5E}", p_s / 86_400.0, g);
    }
    fs::write(dir.join("LINA_period_growth.data"), s).map_err(|e| {
        StarError::IoError(format!("write LINA_period_growth.data: {e}"))
    })
}

/// Writes `LINA_work<mode>.data` and `LINA_eigen<mode>.data` (`star/private/rsp_lina.f90:1010-1166`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lina_mode_logs(
    dir: &Path,
    mode_1b: usize,
    nzn: usize,
    l0: f64,
    ek: f64,
    normc: f64,
    scale: Cpx,
    grid: &RspEnvGrid,
    elr: &[f64],
    elrm: &[f64],
    elrp: &[f64],
    elt: &[f64],
    eltp: &[f64],
    elz0: &[f64],
    elzp: &[f64],
    vrr: &[Cpx],
    vrt: &[Cpx],
    vrc: &[Cpx],
    qwk: &[f64],
    qwkev: &[f64],
    qwkpt: &[f64],
) -> Result<(), StarError> {
    fs::create_dir_all(dir).map_err(|e| {
        StarError::IoError(format!("create_dir_all {}: {e}", dir.display()))
    })?;
    let mut w_buf = String::from(
        "#ZONE  log(T)         X              WORK(P)         WORK(P_NU)      WORK(P_T)        CWORK(P)        CWORK(P_NU)        CWORK(P_T)\n",
    );
    let (mut cw_p, mut cw_ev, mut cw_pt) = (0.0, 0.0, 0.0);
    for i in 1..=nzn {
        cw_p += qwk[i];
        cw_ev += qwkev[i];
        cw_pt += qwkpt[i];
        let _ = writeln!(
            w_buf,
            "{:3} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E}",
            nzn + 1 - i,
            // `star/private/rsp_lina.f90:1098` calls `dlog10` (#198).
            spyres_math::libm_log10(grid.t[i]),
            grid.r[i] / grid.r[nzn],
            qwk[i] / ek,
            qwkev[i] / ek,
            qwkpt[i] / ek,
            cw_p / ek,
            cw_ev / ek,
            cw_pt / ek,
        );
    }
    let _ = writeln!(w_buf, "#KINETIC ENERGY:{ek:15.8E}");
    fs::write(dir.join(format!("LINA_work{mode_1b}.data")), w_buf)
        .map_err(|e| StarError::IoError(format!("write LINA_work: {e}")))?;

    let mut e_buf = String::from(
        "#ZONE  TEMP.           FRAC. RADIUS  ABS(dR/R)       PH(dR/R)        ABS(dT/T)       PH(dT/T)        ABS(dL/L)       PH(dL/L)        ABS(dE_T)       PH(dE_T)\n",
    );
    for i in 1..=nzn {
        let mut vrl = vrt[i]
            .mul_real(elt[i])
            .add(vrr[i].mul_real(elr[i]))
            .add(vrc[i].mul_real(elz0[i]));
        if i > 1 {
            vrl = vrl.add(vrr[i - 1].mul_real(elrm[i]));
        }
        if i < nzn {
            vrl = vrl
                .add(vrt[i + 1].mul_real(eltp[i]))
                .add(vrr[i + 1].mul_real(elrp[i]))
                .add(vrc[i + 1].mul_real(elzp[i]));
        }
        let dvrr = vrr[i].div_real(grid.r[i]).mul(scale);
        let dvrt = vrt[i].div_real(grid.t[i]).mul(scale);
        let dvrl = vrl.div_real(l0).mul(scale);
        let _ = writeln!(
            e_buf,
            "{:3} {:15.6E} {:15.6E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E}",
            nzn + 1 - i,
            grid.t[i],
            grid.r[i] / grid.r[nzn],
            dvrr.abs(),
            dvrr.arg(),
            dvrt.abs(),
            dvrt.arg(),
            dvrl.abs(),
            dvrl.arg(),
            vrc[i].abs() / normc,
            vrc[i].arg(),
        );
    }
    fs::write(dir.join(format!("LINA_eigen{mode_1b}.data")), e_buf)
        .map_err(|e| StarError::IoError(format!("write LINA_eigen: {e}")))?;
    Ok(())
}
