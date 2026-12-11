// SPDX-License-Identifier: GPL-3.0-or-later
//! Faithful transcription of ADIPLS `derive` and its entry `deriv2`
//! (`adipls/adipack.c/gensr/derive.d.f:1-234`, `#171`, `#1301`).
//!
//! The Fortran control flow (labels 10 to 53) is kept as a state machine so
//! that the order of floating-point operations, the degeneracy handling and
//! the values left in `dydx` match upstream. Fortran indices are 1-based and
//! are converted at each access. `write` diagnostics are not reproduced.

#![allow(
    unused_assignments,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use crate::error::AdiplsError;
use crate::print;

/// `epsil` of `derive.d.f:6` (`data epsil/1.d-8/`).
const EPSIL: f64 = 1.0e-8_f64;

#[derive(Clone, Copy)]
enum Label {
    L31,
    L361,
    L362,
    L37,
    L50,
    L51,
    L51100,
    L53,
}

/// Compute `dydx` by `derive` (`second = false`) or `deriv2`
/// (`second = true`), `derive.d.f:1-234`.
///
/// `y(1, n)` is `y[(n - 1) * iy * ipy]` and `dydx(1, n)` is
/// `dydx[(n - 1) * idy * ipdy]`, as in the Fortran calling convention.
///
/// # Errors
///
/// [`AdiplsError::Solver`] when `nn < 4`, where upstream reads `x(4)` and
/// `x(nn - 3)` outside the mesh (`derive.d.f:77`, `:79`, `:171`, `:177`, `:215`, `:217`;
/// deferred issue #1466). The zero fill of
/// `derive.d.f:60-63` has already been done in that case.
pub fn derive_faithful(
    x: &[f64],
    y: &[f64],
    dydx: &mut [f64],
    nn: usize,
    iy: usize,
    idy: usize,
    ipy: usize,
    ipdy: usize,
    second: bool,
) -> Result<(), AdiplsError> {
    let ky = iy * ipy;
    let kdy = idy * ipdy;
    if ipdy != 1 {
        for n in 0..nn {
            dydx[n * kdy] = 0.0_f64;
        }
    }
    if nn < 4 {
        return Err(AdiplsError::Solver {
            routine: if second { "deriv2" } else { "derive" },
            message: "nn < 4 reads the mesh out of range (derive.d.f:77, :79, :171, :177); undefined upstream, deferred issue #1466"
                .to_string(),
        });
    }
    // Fortran 1-based accessors.
    let xf = |m: usize| x[m - 1];
    let yf = |m: usize| y[m - 1];
    let n1 = nn - 1;
    // `nx1`, the offset of the four points format 1000 prints
    // (`derive.d.f:78, 178, 218`).
    let mut nx1 = 0_usize;
    // Format 1000 on `istdpr` (`derive.d.f:122-125, 148-150, 200-203`);
    // fixed numeric formats cannot fail.
    let degeneracy = |nj1: usize, nj2: usize, xs: &[f64]| {
        let pr = print::istdpr();
        if pr > 0 {
            let mut items = vec![print::fu(nj1), print::fu(nj2)];
            items.extend(xs.iter().map(|&v| print::fr(v)));
            let _ = print::wfmt(
                pr,
                "(' **** from derive: degeneracy among x(',i5,') - x(',i5,') = ',1p4e16.8)",
                &items,
            );
        }
    };
    let mut n = 0_usize;
    let mut i = 1_usize;
    let mut j = 0_usize;
    let mut l = 0_usize;
    let mut k = 1 + ky;
    let mut hn = xf(2) - xf(1);
    let mut xn = xf(1).abs();
    let mut hna = hn.abs();
    let mut e = yf(k) - yf(1);
    let mut hn1 = 0.0_f64;
    let mut h3 = 0.0_f64;
    let mut hnin = 0.0_f64;
    let mut xn1 = 0.0_f64;
    let mut hna1 = 0.0_f64;
    let mut ha3 = 0.0_f64;
    let mut a = 0.0_f64;
    let mut b = 0.0_f64;
    let mut c = 0.0_f64;
    let mut d = 0.0_f64;
    let mut dysc = 0.0_f64;
    let mut label;
    if second {
        label = Label::L37;
    } else {
        hn1 = xf(3) - xf(2);
        h3 = xf(4) - xf(3);
        xn1 = xf(4).abs();
        hna1 = hn1.abs();
        ha3 = h3.abs();
        if hn == 0.0 {
            label = Label::L361;
        } else {
            hnin = 1.0_f64 / hn;
            hn1 *= hnin;
            h3 *= hnin;
            label = Label::L31;
        }
    }
    loop {
        match label {
            Label::L31 => {
                let hn2 = 1.0_f64 + hn1;
                let hn3 = hn2 + h3;
                let xxa = (xn + xn1) * EPSIL;
                if hna < xxa || hna1 < xxa || ha3 < xxa {
                    label = Label::L361;
                    continue;
                }
                c = hn2
                    * hn3
                    * (hn2
                        * ((hn1 + h3) * (hn3 + 1.0_f64)
                            - 2.0_f64 * h3
                            - hn1 * hn3)
                        - (h3 * h3 + hn1 * hn3));
                // label 32
                d = hn2 * hn2;
                dysc = hnin;
                let mut f = 1.0_f64;
                b = f * h3;
                f *= hn1;
                hn1 = hn3 * hn3;
                a = d * hn1 * h3;
                b = -hn1 * (b + f);
                d *= f;
                if n == 0 {
                    // label 35
                    j = 1;
                    l = k + ky * 2;
                } else {
                    c = -c;
                }
                // label 36
                dydx[i - 1] = dysc
                    * (a * e + b * (yf(k + ky) - yf(j)) + d * (yf(l) - yf(j)))
                    / c;
                label = Label::L362;
            }
            Label::L361 => {
                degeneracy(nx1 + 1, nx1 + 4, &x[nx1..nx1 + 4]);
                dydx[i - 1] = 0.0_f64;
                label = Label::L362;
            }
            Label::L362 => {
                if n != 0 {
                    return Ok(());
                }
                label = Label::L37;
            }
            Label::L37 => {
                for nn_ in 2..=n1 {
                    n = nn_;
                    i += kdy;
                    j = k;
                    k += ky;
                    xn1 = xn;
                    xn = xf(n).abs();
                    let xxa = (xn1 + xn) * EPSIL;
                    d = e;
                    e = yf(k) - yf(j);
                    hn1 = hn;
                    hn = xf(n + 1) - xf(n);
                    hna1 = hna;
                    hna = hn.abs();
                    if hna >= xxa && hna1 >= xxa {
                        hnin = 1.0_f64 / hn;
                        hn1 *= hnin;
                        c = hn1 * (1.0_f64 + hn1);
                        if second {
                            a = hn1;
                            b = -1.0_f64;
                            c *= 0.5_f64;
                            dysc = hnin * hnin;
                        } else {
                            a = hn1 * hn1;
                            b = 1.0_f64;
                            dysc = hnin;
                        }
                        dydx[i - 1] = dysc * (a * e + b * d) / c;
                    } else {
                        dydx[i - 1] = dydx[i - 1 - kdy];
                        degeneracy(
                            n - 1,
                            n + 1,
                            &[xf(n - 1), xf(n), xf(n + 1)],
                        );
                    }
                }
                // After the DO loop `n` is `n1 + 1` (nonzero).
                n = n1 + 1;
                h3 = xf(nn - 2) - xf(nn - 3);
                ha3 = h3.abs();
                h3 *= hnin;
                xn = xf(nn).abs();
                xn1 = xf(nn - 3).abs();
                nx1 = nn - 4;
                if second {
                    label = Label::L50;
                } else {
                    i += kdy;
                    j = k;
                    k -= ky * 3;
                    l = k;
                    e = -e;
                    label = Label::L31;
                }
            }
            Label::L50 => {
                j = i;
                k = i - kdy;
                l = k - kdy;
                i += kdy;
                label = Label::L51;
            }
            Label::L51 => {
                a = 1.0_f64 + hn1;
                b = a + h3;
                c = hn1 + h3;
                let xxa = (xn1 + xn) * EPSIL;
                if hna >= xxa && hna1 >= xxa && ha3 >= xxa {
                    dydx[i - 1] = (a * b / (hn1 * c)) * dydx[j - 1]
                        - (b / (hn1 * h3)) * dydx[k - 1]
                        + (a / (c * h3)) * dydx[l - 1];
                    label = Label::L53;
                } else {
                    label = Label::L51100;
                }
            }
            Label::L51100 => {
                degeneracy(nx1 + 1, nx1 + 4, &x[nx1..nx1 + 4]);
                dydx[i - 1] = 0.0_f64;
                label = Label::L53;
            }
            Label::L53 => {
                if i == 1 {
                    return Ok(());
                }
                i = 1;
                j = i + kdy;
                k = j + kdy;
                l = k + kdy;
                hn = xf(2) - xf(1);
                hn1 = xf(3) - xf(2);
                h3 = xf(4) - xf(3);
                xn = xf(1).abs();
                xn1 = xf(4).abs();
                nx1 = 0;
                hna = hn.abs();
                hna1 = hn1.abs();
                ha3 = h3.abs();
                if hn == 0.0 {
                    label = Label::L51100;
                } else {
                    hnin = 1.0_f64 / hn;
                    hn1 *= hnin;
                    h3 *= hnin;
                    label = Label::L51;
                }
            }
        }
    }
}
