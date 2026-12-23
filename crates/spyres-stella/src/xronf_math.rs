// SPDX-License-Identifier: GPL-3.0-or-later
//! Auxiliary math, indexing, sorting, atomic, and BLAS helpers linked by
//! MESA 26.4.1 STELLA `xronfict` (`#172`).
//!
//! Sources under `stella/vladsf/`:
//! - `bessi0.f`, `bessk0ex.f`, `dmach.f`, `lnblnk.f`
//! - `ndex.f` (`ndex`, `ndexd`, `ndexs`, `ndexi`)
//! - `tablsort.f` (`tablsort`, `stblsort`, `itablsrt`)
//! - `valence_nl.f`, `gffcalc.f`, `hMinusAbsorp.f`
//! - `blas.f` (`dasum`, `dcopy`, `scopy`)
//! - `sparseblas.f` (`sgthr`, `igather`, `icopy`)

#![allow(
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::missing_panics_doc,
    clippy::approx_constant,
    clippy::manual_midpoint
)]

use spyres_math::crlibm::{exp_rn, log10_rn, log_rn, pow_rn};
use spyres_math::powi_f90;

use crate::error::StellaError;

/// Convert a single-precision Fortran literal to `f64` matching gfortran
/// without `-fdefault-real-8`.
#[inline]
pub(crate) const fn r4(x: f32) -> f64 {
    x as f64
}

/// Modified Bessel function `I0(x)` (`stella/vladsf/bessi0.f`).
#[must_use]
pub fn bessi0(x: f64) -> f64 {
    const P1: f64 = 1.0;
    const P2: f64 = 3.515_622_9;
    const P3: f64 = 3.089_942_4;
    const P4: f64 = 1.206_749_2;
    const P5: f64 = 0.265_973_2;
    const P6: f64 = 0.036_076_8;
    const P7: f64 = 0.004_581_3;
    const Q1: f64 = 0.398_942_28;
    const Q2: f64 = 0.013_285_92;
    const Q3: f64 = 0.002_253_19;
    const Q4: f64 = -0.001_575_65;
    const Q5: f64 = 0.009_162_81;
    const Q6: f64 = -0.020_577_06;
    const Q7: f64 = 0.026_355_37;
    const Q8: f64 = -0.016_476_33;
    const Q9: f64 = 0.003_923_77;

    let ax = x.abs();
    if ax < r4(3.75) {
        let y = powi_f90(x / r4(3.75), 2);
        P1 + y * (P2 + y * (P3 + y * (P4 + y * (P5 + y * (P6 + y * P7)))))
    } else {
        let y = r4(3.75) / ax;
        (exp_rn(ax) / ax.sqrt())
            * (Q1
                + y * (Q2
                    + y * (Q3
                        + y * (Q4
                            + y * (Q5
                                + y * (Q6 + y * (Q7 + y * (Q8 + y * Q9))))))))
    }
}

/// Exponentially scaled modified Bessel function `exp(x) * K0(x)`
/// (`stella/vladsf/bessk0ex.f`).
#[must_use]
pub fn bessk0ex(x: f64) -> f64 {
    const P1: f64 = -0.577_215_66;
    const P2: f64 = 0.422_784_20;
    const P3: f64 = 0.230_697_56;
    const P4: f64 = 0.034_885_90;
    const P5: f64 = 0.002_626_98;
    const P6: f64 = 0.000_107_50;
    const P7: f64 = 0.000_007_4;
    const Q1: f64 = 1.253_314_14;
    const Q2: f64 = -0.078_323_58;
    const Q3: f64 = 0.021_895_68;
    const Q4: f64 = -0.010_624_46;
    const Q5: f64 = 0.005_878_72;
    const Q6: f64 = -0.002_515_40;
    const Q7: f64 = 0.000_532_08;

    if x <= r4(2.0) {
        let y = x * x / r4(4.0);
        ((-log_rn(x / r4(2.0)) * bessi0(x))
            + (P1
                + y * (P2
                    + y * (P3 + y * (P4 + y * (P5 + y * (P6 + y * P7)))))))
            * exp_rn(x)
    } else {
        let y = r4(2.0) / x;
        (Q1 + y * (Q2 + y * (Q3 + y * (Q4 + y * (Q5 + y * (Q6 + y * Q7))))))
            / x.sqrt()
    }
}

/// Machine constants matching `stella/vladsf/dmach.f`.
///
/// - `job == 1`: machine epsilon (`2^-52`).
/// - `job == 2`: smallest positive normal `f64` (`TINY(0.d0)`).
/// - `job == 3`: `1.0 / TINY(0.d0)`.
#[must_use]
pub fn dmach(job: i32) -> f64 {
    let mut eps = 1.0_f64;
    loop {
        eps /= 2.0;
        let s = 1.0 + eps;
        if s <= 1.0 {
            break;
        }
    }
    eps *= 2.0;
    let tiny = f64::MIN_POSITIVE;
    let huge = 1.0 / tiny;
    match job {
        1 => eps,
        2 => tiny,
        3 => huge,
        _ => 0.0,
    }
}

/// Length of `s` up to the first NUL byte, trimmed of trailing ASCII spaces
/// (`stella/vladsf/lnblnk.f`).
#[must_use]
pub fn lnblnk(s: &str) -> usize {
    let bytes = s.as_bytes();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    for i in (0..end).rev() {
        if bytes[i] != b' ' {
            return i + 1;
        }
    }
    0
}

/// Double-precision binary range index wrapper (`ndex.f:1-6`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if binary search fails to bracket `x0`.
pub fn ndex(x0: f64, x: &[f64]) -> Result<usize, StellaError> {
    ndexd(x0, x)
}

/// Find 1-based index `i` such that `x[i-1] <= x0 < x[i]` (increasing) or
/// `x[i-1] >= x0 > x[i]` (decreasing), returning `0` or `x.len()` outside
/// range (`stella/vladsf/ndex.f:8-107`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if binary search fails within `n` tries.
pub fn ndexd(x0: f64, x: &[f64]) -> Result<usize, StellaError> {
    let n = x.len();
    if n <= 1 {
        return Ok(1);
    }
    if x[1] < x[0] {
        if x0 > x[0] {
            return Ok(0);
        }
        if x0 <= x[n - 1] {
            return Ok(n);
        }
        let mut ilow = 1usize;
        let mut ihigh = n;
        for _ in 0..n {
            let ihalf = (ihigh + ilow) / 2;
            if x0 > x[ihalf - 1] {
                ihigh = ihalf;
            } else {
                ilow = ihalf;
            }
            if ihigh - ilow == 1 {
                return Ok(ilow);
            }
        }
        return Err(StellaError::Convergence(
            "NDEXD unable to find correct range index (decreasing)".to_string(),
        ));
    }
    if x0 < x[0] {
        return Ok(0);
    }
    if x0 > x[n - 1] {
        return Ok(n);
    }
    let mut ilow = 1usize;
    let mut ihigh = n;
    for _ in 0..n {
        let ihalf = (ihigh + ilow) / 2;
        if x0 >= x[ihalf - 1] {
            ilow = ihalf;
        } else {
            ihigh = ihalf;
        }
        if ihigh - ilow == 1 {
            return Ok(ilow);
        }
    }
    Err(StellaError::Convergence(
        "NDEXD unable to find correct range index (increasing)".to_string(),
    ))
}

/// Single-precision binary range index returning a 1-based index
/// (`stella/vladsf/ndex.f:109-208`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if binary search fails within `n` tries.
pub fn ndexs(x0: f32, x: &[f32]) -> Result<usize, StellaError> {
    let n = x.len();
    if n <= 1 {
        return Ok(1);
    }
    if x[1] < x[0] {
        if x0 > x[0] {
            return Ok(0);
        }
        if x0 <= x[n - 1] {
            return Ok(n);
        }
        let mut ilow = 1usize;
        let mut ihigh = n;
        for _ in 0..n {
            let ihalf = (ihigh + ilow) / 2;
            if x0 > x[ihalf - 1] {
                ihigh = ihalf;
            } else {
                ilow = ihalf;
            }
            if ihigh - ilow == 1 {
                return Ok(ilow);
            }
        }
        return Err(StellaError::Convergence(
            "NDEXS unable to find correct range index (decreasing)".to_string(),
        ));
    }
    if x0 < x[0] {
        return Ok(0);
    }
    if x0 > x[n - 1] {
        return Ok(n);
    }
    let mut ilow = 1usize;
    let mut ihigh = n;
    for _ in 0..n {
        let ihalf = (ihigh + ilow) / 2;
        if x0 >= x[ihalf - 1] {
            ilow = ihalf;
        } else {
            ihigh = ihalf;
        }
        if ihigh - ilow == 1 {
            return Ok(ilow);
        }
    }
    Err(StellaError::Convergence(
        "NDEXS unable to find correct range index (increasing)".to_string(),
    ))
}

/// Integer binary range index returning a 1-based index
/// (`stella/vladsf/ndex.f:210-308`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if binary search fails within `n` tries.
pub fn ndexi(x0: i32, x: &[i32]) -> Result<usize, StellaError> {
    let n = x.len();
    if n <= 1 {
        return Ok(1);
    }
    if x[1] < x[0] {
        if x0 > x[0] {
            return Ok(0);
        }
        if x0 <= x[n - 1] {
            return Ok(n);
        }
        let mut ilow = 1usize;
        let mut ihigh = n;
        for _ in 0..n {
            let ihalf = (ihigh + ilow) / 2;
            if x0 > x[ihalf - 1] {
                ihigh = ihalf;
            } else {
                ilow = ihalf;
            }
            if ihigh - ilow == 1 {
                return Ok(ilow);
            }
        }
        return Err(StellaError::Convergence(
            "NDEXI unable to find correct range index (decreasing)".to_string(),
        ));
    }
    if x0 < x[0] {
        return Ok(0);
    }
    if x0 > x[n - 1] {
        return Ok(n);
    }
    let mut ilow = 1usize;
    let mut ihigh = n;
    for _ in 0..n {
        let ihalf = (ihigh + ilow) / 2;
        if x0 >= x[ihalf - 1] {
            ilow = ihalf;
        } else {
            ihigh = ihalf;
        }
        if ihigh - ilow == 1 {
            return Ok(ilow);
        }
    }
    Err(StellaError::Convergence(
        "NDEXI unable to find correct range index (increasing)".to_string(),
    ))
}

/// Press et al. heapsort returning 1-based indices into `arrin`
/// (`tablsort.f:4-165`). Ascending when `iorder >= 0`, descending otherwise.
pub fn tablsort(arrin: &[f64], indx: &mut [i32], iorder: i32) {
    let n = arrin.len();
    if n == 0 {
        return;
    }
    if n <= 1 {
        indx[0] = 1;
        return;
    }
    for (j, slot) in indx[..n].iter_mut().enumerate() {
        *slot = i32::try_from(j + 1).expect("index fits i32");
    }
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let indxt: i32;
        let q: f64;
        if l > 1 {
            l -= 1;
            indxt = indx[l - 1];
            q = arrin[indxt as usize - 1];
        } else {
            indxt = indx[ir - 1];
            q = arrin[indxt as usize - 1];
            indx[ir - 1] = indx[0];
            ir -= 1;
            if ir == 1 {
                indx[0] = indxt;
                return;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir {
                let a = arrin[indx[j - 1] as usize - 1];
                let b = arrin[indx[j] as usize - 1];
                if (iorder >= 0 && a < b) || (iorder < 0 && a > b) {
                    j += 1;
                }
            }
            let cand = arrin[indx[j - 1] as usize - 1];
            if (iorder >= 0 && q < cand) || (iorder < 0 && q > cand) {
                indx[i - 1] = indx[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        indx[i - 1] = indxt;
    }
}

/// Single-precision variant of [`tablsort`] (`tablsort.f:169-329`).
pub fn stblsort(arrin: &[f32], indx: &mut [i32], iorder: i32) {
    let n = arrin.len();
    if n == 0 {
        return;
    }
    if n <= 1 {
        indx[0] = 1;
        return;
    }
    for (j, slot) in indx[..n].iter_mut().enumerate() {
        *slot = i32::try_from(j + 1).expect("index fits i32");
    }
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let indxt: i32;
        let q: f32;
        if l > 1 {
            l -= 1;
            indxt = indx[l - 1];
            q = arrin[indxt as usize - 1];
        } else {
            indxt = indx[ir - 1];
            q = arrin[indxt as usize - 1];
            indx[ir - 1] = indx[0];
            ir -= 1;
            if ir == 1 {
                indx[0] = indxt;
                return;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir {
                let a = arrin[indx[j - 1] as usize - 1];
                let b = arrin[indx[j] as usize - 1];
                if (iorder >= 0 && a < b) || (iorder < 0 && a > b) {
                    j += 1;
                }
            }
            let cand = arrin[indx[j - 1] as usize - 1];
            if (iorder >= 0 && q < cand) || (iorder < 0 && q > cand) {
                indx[i - 1] = indx[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        indx[i - 1] = indxt;
    }
}

/// Integer variant of [`tablsort`] (`tablsort.f:333-494`).
pub fn itablsrt(arrin: &[i32], indx: &mut [i32], iorder: i32) {
    let n = arrin.len();
    if n == 0 {
        return;
    }
    if n <= 1 {
        indx[0] = 1;
        return;
    }
    for (j, slot) in indx[..n].iter_mut().enumerate() {
        *slot = i32::try_from(j + 1).expect("index fits i32");
    }
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let indxt: i32;
        let iq: i32;
        if l > 1 {
            l -= 1;
            indxt = indx[l - 1];
            iq = arrin[indxt as usize - 1];
        } else {
            indxt = indx[ir - 1];
            iq = arrin[indxt as usize - 1];
            indx[ir - 1] = indx[0];
            ir -= 1;
            if ir == 1 {
                indx[0] = indxt;
                return;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir {
                let a = arrin[indx[j - 1] as usize - 1];
                let b = arrin[indx[j] as usize - 1];
                if (iorder >= 0 && a < b) || (iorder < 0 && a > b) {
                    j += 1;
                }
            }
            let cand = arrin[indx[j - 1] as usize - 1];
            if (iorder >= 0 && iq < cand) || (iorder < 0 && iq > cand) {
                indx[i - 1] = indx[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        indx[i - 1] = indxt;
    }
}

/// Principal and angular momentum quantum numbers `(n, l)` of the outermost
/// partially filled shell assuming sequential filling (`valence_nl.f`).
///
/// # Errors
/// Returns [`StellaError::Parse`] if no shell fits `z - i + 1` electrons.
pub fn valence_nl(z: i32, i: i32) -> Result<(i32, i32), StellaError> {
    let ne = z - i + 1;
    for n in 1..=99 {
        let ne_full_shell = (n * (n + 1) * (2 * n + 1)) / 3;
        if ne <= ne_full_shell {
            for l in 0..n {
                let ne_lim = ((n - 1) * n * (2 * n - 1)) / 3 + 2 * l * l;
                let max_shell = 2 * (2 * l + 1);
                let excess = ne - ne_lim;
                if excess <= max_shell {
                    return Ok((n, l));
                }
            }
        }
    }
    Err(StellaError::Parse(format!(
        "couldn't find n,l for z = {z} i = {i}"
    )))
}

/// Free-free Gaunt factors following Gronenschild & Mewe (1978)
/// (`stella/vladsf/gffcalc.f`).
///
/// `gauntff` has Fortran column-major shape `(freqdim, iondim)` and `freq` has
/// length at least `nfreq`. Preserves upstream `bc`, `h`, and `real*4`-widened
/// `pi`, `1.2`, and `0.37` literals verbatim.
pub fn gffcalc(
    gauntff: &mut [f64],
    t: f64,
    freq: &[f64],
    nfreq: usize,
    freqdim: usize,
    iondim: usize,
) {
    const BC: f64 = 1.380_54e-16;
    const H: f64 = 6.626_2e-27;
    // Upstream omits `d` on `pi`, `1.2`, and `0.37` (`gffcalc.f:21,33-34`; #2146).
    const PI_F32: f64 = r4(3.141_592_7);
    const COEF_A: f64 = r4(1.2);
    const COEF_B: f64 = r4(0.37);

    let bctinv = 1.0 / (BC * t);
    let sr3pi = (3.0 / PI_F32).sqrt();
    for i in 1..=iondim {
        let z2t = f64::from(i32::try_from(i * i).expect("i^2 fits i32")) / t;
        let gamma2 = 1.578e+05 * z2t;
        let xcoef = 0.5 * (1.0 + (10.0 * gamma2).sqrt());
        let g2log = log10_rn(gamma2);
        let a = COEF_A * exp_rn(-powi_f90((g2log - 1.0) / 3.7, 2));
        let b = COEF_B * exp_rn(-powi_f90((g2log + 1.0) * 0.5, 2));
        let col_offset = (i - 1) * freqdim;
        for nf in 0..nfreq {
            let u = H * freq[nf] * bctinv;
            let ulog = log10_rn(u);
            let term1 = sr3pi * bessk0ex(xcoef * u);
            let term2 = a - b * ulog;
            gauntff[col_offset + nf] =
                (powi_f90(term1, 2) + powi_f90(term2, 2)).sqrt();
        }
    }
}

/// Negative hydrogen ion free-free opacity (`hMinusAbsorp.f:18-58`; `#2140`).
///
/// Wavelength `wlength_um` is in micrometers, temperature `temp_k` in kelvin.
/// Preserves implicit `REAL*4` `DATA` tables and the upstream undeclared
/// static integer `n = 0` (`-fno-automatic`), which makes `n/2 + 0.5d0` evaluate
/// to `0.5_f64` every iteration (`#2140`).
#[must_use]
#[allow(clippy::too_many_lines, clippy::excessive_precision)]
pub fn calc_k_ff_wl(temp_k: f64, wlength_um: f64) -> f64 {
    const FF_AN_S: [f64; 6] = [
        r4(518.1021),
        r4(473.2636),
        r4(-482.2089),
        r4(115.5291),
        r4(0.0),
        r4(0.0),
    ];
    const FF_BN_S: [f64; 6] = [
        r4(-734.8666),
        r4(1443.4137),
        r4(-737.1616),
        r4(169.6374),
        r4(0.0),
        r4(0.0),
    ];
    const FF_CN_S: [f64; 6] = [
        r4(1021.1775),
        r4(-1977.3395),
        r4(1096.8827),
        r4(-245.649),
        r4(0.0),
        r4(0.0),
    ];
    const FF_DN_S: [f64; 6] = [
        r4(-479.0721),
        r4(922.3575),
        r4(-521.1341),
        r4(114.2430),
        r4(0.0),
        r4(0.0),
    ];
    const FF_EN_S: [f64; 6] = [
        r4(93.1373),
        r4(-178.9275),
        r4(101.7963),
        r4(-21.9972),
        r4(0.0),
        r4(0.0),
    ];
    const FF_FN_S: [f64; 6] = [
        r4(-6.4285),
        r4(12.36),
        r4(-7.0571),
        r4(1.5097),
        r4(0.0),
        r4(0.0),
    ];
    const FF_AN_G: [f64; 6] = [
        r4(0.0),
        r4(2483.3460),
        r4(-3449.8890),
        r4(2200.04),
        r4(-696.271),
        r4(88.283),
    ];
    const FF_BN_G: [f64; 6] = [
        r4(0.0),
        r4(285.827),
        r4(-1158.382),
        r4(2427.719),
        r4(-1841.4),
        r4(444.517),
    ];
    const FF_CN_G: [f64; 6] = [
        r4(0.0),
        r4(-2054.291),
        r4(8746.523),
        r4(-13651.105),
        r4(8624.97),
        r4(-1863.864),
    ];
    const FF_DN_G: [f64; 6] = [
        r4(0.0),
        r4(2827.776),
        r4(-11485.632),
        r4(16755.524),
        r4(-10051.53),
        r4(2095.288),
    ];
    const FF_EN_G: [f64; 6] = [
        r4(0.0),
        r4(-1341.537),
        r4(5303.6090),
        r4(-7510.494),
        r4(4400.067),
        r4(-901.788),
    ];
    const FF_FN_G: [f64; 6] = [
        r4(0.0),
        r4(208.952),
        r4(-812.939),
        r4(1132.738),
        r4(-655.02),
        r4(132.985),
    ];

    if wlength_um <= 0.182 || temp_k <= 0.0 {
        return 0.0;
    }
    let t5040 = 5040.0 / temp_k;
    if t5040 < r4(0.5) || t5040 > r4(3.6) {
        return 0.0;
    }
    let (an, bn, cn, dn, en, fn_tab) = if wlength_um < 0.3645 {
        (&FF_AN_S, &FF_BN_S, &FF_CN_S, &FF_DN_S, &FF_EN_S, &FF_FN_S)
    } else {
        (&FF_AN_G, &FF_BN_G, &FF_CN_G, &FF_DN_G, &FF_EN_G, &FF_FN_G)
    };
    let wl2 = powi_f90(wlength_um, 2);
    let wl3 = powi_f90(wlength_um, 3);
    let wl4 = powi_f90(wlength_um, 4);
    let t_pow = pow_rn(t5040, 0.5);
    let mut ff_func_sum = 0.0;
    for i in 0..6 {
        ff_func_sum += t_pow
            * (wl2 * an[i]
                + bn[i]
                + cn[i] / wlength_um
                + dn[i] / wl2
                + en[i] / wl3
                + fn_tab[i] / wl4);
    }
    1.0e-29 * ff_func_sum
}

/// Negative hydrogen ion bound-free cross section (`hMinusAbsorp.f:59-82`;
/// `#2139`).
///
/// Wavelength `wlength_um` is in micrometers, temperature `temp_k` in kelvin.
#[must_use]
pub fn calc_k_bf_wl(temp_k: f64, wlength_um: f64, type_return: i32) -> f64 {
    // `calc_K_bf_wl` lacks `implicit real*8` (`hMinusAbsorp.f:59-64`; #2139),
    // so `bf_alpha` and `bf_lambda0` are implicit `REAL*4`.
    const BF_ALPHA: f64 = r4(1.439e4);
    const BF_LAMBDA0: f64 = r4(1.6419);
    // Upstream `DATA bf_Cn` uses real*4 literals widened to f64 (#2139).
    const BF_CN: [f64; 6] = [
        r4(152.519),
        r4(49.534),
        r4(-118.858),
        r4(92.536),
        r4(-34.194),
        r4(4.982),
    ];
    if temp_k <= 0.0 || wlength_um < 0.125 || wlength_um > r4(1.6419) {
        return 0.0;
    }
    let mut bf_func_sum = 0.0;
    // `1 / bf_lambda0` evaluates in `REAL*4` because neither operand is `REAL*8`
    // (`hMinusAbsorp.f:64,73,75`; #2139).
    let diff = 1.0 / wlength_um - r4(1.0_f32 / 1.6419_f32);
    for (idx, &cn) in BF_CN.iter().enumerate() {
        let i = f64::from(i32::try_from(idx + 1).expect("idx fits i32"));
        bf_func_sum += cn * pow_rn(diff, i / 2.0 - 0.5);
    }
    let bf_sigma_lambda =
        1.0e-18 * powi_f90(wlength_um, 3) * pow_rn(diff, 1.5) * bf_func_sum;
    if type_return == 4 {
        return bf_sigma_lambda;
    }
    r4(0.750)
        * pow_rn(temp_k, -2.5)
        * exp_rn(BF_ALPHA / (BF_LAMBDA0 * temp_k))
        * (1.0 - exp_rn(-BF_ALPHA / (wlength_um * temp_k)))
        * bf_sigma_lambda
}

/// Negative hydrogen ion absorption dispatcher (`hMinusAbsorp.f:1-17`).
///
/// Mode `1` returns bound-free plus free-free (`#2139`, `#2140`); modes `2`
/// and `4` return bound-free (`#2139`, mode `4` called by `opacityt.f:145`);
/// mode `3` returns free-free (`#2140`); other values return `r4(333.33)`.
///
/// # Errors
/// Currently infallible; retains `Result<f64, StellaError>` for API stability.
pub fn hminus_absorp(
    temp_k: f64,
    wlength_um: f64,
    p_type_absrb: i32,
) -> Result<f64, StellaError> {
    match p_type_absrb {
        1 => Ok(calc_k_bf_wl(temp_k, wlength_um, p_type_absrb)
            + calc_k_ff_wl(temp_k, wlength_um)),
        2 | 4 => Ok(calc_k_bf_wl(temp_k, wlength_um, p_type_absrb)),
        3 => Ok(calc_k_ff_wl(temp_k, wlength_um)),
        _ => Ok(r4(333.33)),
    }
}

/// Sum of absolute values matching `blas.f::DASUM` (6-way unrolled grouping).
#[must_use]
pub fn dasum(dx: &[f64]) -> f64 {
    let n = dx.len();
    let mut sum = 0.0_f64;
    if n == 0 {
        return 0.0;
    }
    let m = n % 6;
    for &v in &dx[..m] {
        sum += v.abs();
    }
    if n < 6 {
        return sum;
    }
    let mut i = m;
    while i < n {
        sum += dx[i].abs()
            + dx[i + 1].abs()
            + dx[i + 2].abs()
            + dx[i + 3].abs()
            + dx[i + 4].abs()
            + dx[i + 5].abs();
        i += 6;
    }
    sum
}

/// Copy `n` double-precision elements (`blas.f::DCOPY`, unit stride).
pub fn dcopy(dx: &[f64], dy: &mut [f64], n: usize) {
    dy[..n].copy_from_slice(&dx[..n]);
}

/// Copy `n` single-precision elements (`blas.f::SCOPY`, unit stride).
pub fn scopy(sx: &[f32], sy: &mut [f32], n: usize) {
    sy[..n].copy_from_slice(&sx[..n]);
}

/// Copy `n` integer elements (`sparseblas.f::ICOPY`, unit stride).
pub fn icopy(dx: &[i32], dy: &mut [i32], n: usize) {
    dy[..n].copy_from_slice(&dx[..n]);
}

/// Gather single-precision values using 1-based `indx` (`sparseblas.f::SGTHR`).
pub fn sgthr(n: usize, y: &[f32], x: &mut [f32], indx: &[i32]) {
    for i in 0..n {
        x[i] = y[indx[i] as usize - 1];
    }
}

/// Gather integer values using 1-based `index` (`sparseblas.f::IGATHER`).
pub fn igather(n: usize, a: &mut [i32], b: &[i32], index: &[i32]) {
    for i in 0..n {
        a[i] = b[index[i] as usize - 1];
    }
}
