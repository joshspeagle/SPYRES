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

/// Writes `x` as gfortran's `Ew.d` (`letter = 'E'`) or `Dw.d`
/// (`letter = 'D'`) edit descriptor, right-justified in `w` columns.
///
/// A finite value is `0.` and `d` correctly rounded digits, then
/// `E+ee`/`E-ee` for $|e| \le 99$ or `+eee`/`-eee` (no letter) beyond. Zero
/// of either sign is unsigned (`-fno-sign-zero`, `utils/makefile_header:132`).
/// When the field is one column short, gfortran drops the optional leading
/// zero (`-.1234567890D+01`); when still too wide, it writes `w` asterisks.
/// NaN is `NaN`; infinities are `Infinity` or `-Infinity` when they fit,
/// else `Inf`/`-Inf`. The expected bytes come from the MESA SDK compiler
/// (`benchmarks/fortran_mesa/rsp_lina_format_oracle/`).
pub(crate) fn write_gfortran_ed(
    out: &mut String,
    x: f64,
    w: usize,
    d: usize,
    letter: char,
) {
    let tok = if x.is_nan() {
        String::from("NaN")
    } else if x.is_infinite() {
        gfortran_inf(x, w)
    } else {
        let sign = if x < 0.0 && x != 0.0 { "-" } else { "" };
        let (digits, exp) = if x == 0.0 {
            ("0".repeat(d), 0_i32)
        } else {
            let sci = format!("{:.*e}", d - 1, x.abs());
            let (mant, exp_s) = sci
                .split_once('e')
                .expect("Rust's `{:e}` output always has an exponent");
            let digits: String =
                mant.chars().filter(char::is_ascii_digit).collect();
            let exp = exp_s
                .parse::<i32>()
                .expect("Rust's `{:e}` exponent is an integer")
                + 1;
            (digits, exp)
        };
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        let exp_part = if abs_exp <= 99 {
            format!("{letter}{exp_sign}{abs_exp:02}")
        } else {
            format!("{exp_sign}{abs_exp:03}")
        };
        let full = format!("{sign}0.{digits}{exp_part}");
        if full.len() <= w {
            full
        } else {
            let short = format!("{sign}.{digits}{exp_part}");
            if short.len() <= w {
                short
            } else {
                "*".repeat(w)
            }
        }
    };
    let _ = write!(out, "{tok:>w$}");
}

/// Writes `x` as gfortran's `Fw.d` edit descriptor (see
/// [`write_gfortran_ed`]); a value that rounds to zero is unsigned
/// (`-fno-sign-zero`).
pub(crate) fn write_gfortran_f(out: &mut String, x: f64, w: usize, d: usize) {
    let tok = if x.is_nan() {
        String::from("NaN")
    } else if x.is_infinite() {
        gfortran_inf(x, w)
    } else {
        let mag = format!("{:.*}", d, x.abs());
        let is_zero = mag.chars().all(|c| c == '0' || c == '.');
        let sign = if x < 0.0 && !is_zero { "-" } else { "" };
        let full = format!("{sign}{mag}");
        if full.len() <= w {
            full
        } else if let Some(short) = full
            .strip_prefix("0.")
            .map(|r| format!(".{r}"))
            .or_else(|| full.strip_prefix("-0.").map(|r| format!("-.{r}")))
            .filter(|t| t.len() <= w)
        {
            short
        } else {
            "*".repeat(w)
        }
    };
    let _ = write!(out, "{tok:>w$}");
}

/// Writes `v` as gfortran's `Iw` edit descriptor (asterisks on overflow).
pub(crate) fn write_gfortran_i(out: &mut String, v: usize, w: usize) {
    let tok = v.to_string();
    if tok.len() <= w {
        let _ = write!(out, "{tok:>w$}");
    } else {
        out.push_str(&"*".repeat(w));
    }
}

fn gfortran_inf(x: f64, w: usize) -> String {
    let (long, short) = if x < 0.0 {
        ("-Infinity", "-Inf")
    } else {
        ("Infinity", "Inf")
    };
    if long.len() <= w {
        long.to_owned()
    } else if short.len() <= w {
        short.to_owned()
    } else {
        "*".repeat(w)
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
    // `'(I3,2X,99e16.5)'` (`star/private/rsp_build.f90:240-241`).
    for (idx, (&p_s, &g)) in
        periods_sec.iter().zip(growth_rates.iter()).enumerate()
    {
        write_gfortran_i(&mut s, idx, 3);
        s.push_str("  ");
        write_gfortran_ed(&mut s, p_s / 86_400.0, 16, 5, 'E');
        write_gfortran_ed(&mut s, g, 16, 5, 'E');
        s.push('\n');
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
        // `'(I3,2(tr1,e15.8),6(tr1,e15.8))'` (`star/private/rsp_lina.f90:1096-1099`).
        write_gfortran_i(&mut w_buf, nzn + 1 - i, 3);
        for v in [
            // `star/private/rsp_lina.f90:1098` calls `dlog10` (#198).
            spyres_math::libm_log10(grid.t[i]),
            grid.r[i] / grid.r[nzn],
            qwk[i] / ek,
            qwkev[i] / ek,
            qwkpt[i] / ek,
            cw_p / ek,
            cw_ev / ek,
            cw_pt / ek,
        ] {
            w_buf.push(' ');
            write_gfortran_ed(&mut w_buf, v, 15, 8, 'E');
        }
        w_buf.push('\n');
    }
    // `'("#KINETIC ENERGY:",e15.8)'` (`star/private/rsp_lina.f90:1101`).
    w_buf.push_str("#KINETIC ENERGY:");
    write_gfortran_ed(&mut w_buf, ek, 15, 8, 'E');
    w_buf.push('\n');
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
        // `'(I3,tr1,e15.6,tr1,e15.6,8(tr1,e15.8))'` (`star/private/rsp_lina.f90:1137-1142`).
        write_gfortran_i(&mut e_buf, nzn + 1 - i, 3);
        for (k, v) in [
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
        ]
        .into_iter()
        .enumerate()
        {
            e_buf.push(' ');
            let d = if k < 2 { 6 } else { 8 };
            write_gfortran_ed(&mut e_buf, v, 15, d, 'E');
        }
        e_buf.push('\n');
    }
    fs::write(dir.join(format!("LINA_eigen{mode_1b}.data")), e_buf)
        .map_err(|e| StarError::IoError(format!("write LINA_eigen: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod gfortran_format_tests {
    use super::{write_gfortran_ed, write_gfortran_f};

    /// Output of `gen_rsp_lina_format_oracle.f90`, built with the MESA SDK
    /// gfortran and MESA's star flags: per row, the value's bits in hex, then
    /// `e15.8|e15.6|e16.5|d16.10|F7.4|`.
    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/rsp_lina_format_oracle/expected.txt"
    ));

    /// Every oracle row matches byte for byte through all five descriptors.
    #[test]
    fn lina_and_work_formats_match_gfortran_for_every_oracle_row() {
        let mut rows = 0;
        for (i, line) in ORACLE.lines().enumerate() {
            let (hex, written) = line.split_at(17);
            let bits =
                u64::from_str_radix(hex.trim_end(), 16).unwrap_or_else(|e| {
                    panic!("row {}: bad hex {hex:?}: {e}", i + 1)
                });
            let x = f64::from_bits(bits);
            let mut expected = String::new();
            write_gfortran_ed(&mut expected, x, 15, 8, 'E');
            expected.push('|');
            write_gfortran_ed(&mut expected, x, 15, 6, 'E');
            expected.push('|');
            write_gfortran_ed(&mut expected, x, 16, 5, 'E');
            expected.push('|');
            write_gfortran_ed(&mut expected, x, 16, 10, 'D');
            expected.push('|');
            write_gfortran_f(&mut expected, x, 7, 4);
            expected.push('|');
            assert_eq!(written, expected, "row {}, bits {hex}", i + 1);
            rows += 1;
        }
        assert_eq!(rows, 46, "every oracle row is read");
    }
}
