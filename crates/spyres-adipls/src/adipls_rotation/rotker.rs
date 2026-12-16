// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotational splitting kernel `delta3` and driver `rotker`.

use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, libm_pow,
};

use crate::error::AdiplsError;
use crate::gensr::vinta;

use super::bvp::{sph, uhx};
use super::delta12::{delta1, delta2, Delta2State};
use super::{oms2_single, pi_atan, sqrtss_x86, SP_1E_6};

/// Second-order distortion term `delta3` (`delta3`,
/// `adipls/adipack.c/adipls/delta3.d.f:1-149`). `u` has leading dimension 2.
/// Returns `(del3, del3as_nn)`; upstream only sets `del3as(nn)`.
#[must_use]
pub fn delta3(
    cs: &[f64; 50],
    x: &[f64],
    y: &[f64],
    u: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
) -> (Vec<f64>, f64) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let freq = f_sqrt_mesa(sig);
    let oms2 = f64::from(oms2_single(cs));
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut dpr = vec![0.0_f64; nn];
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    let mut eta = vec![0.0_f64; nn];
    let mut q = vec![0.0_f64; nn];
    let mut uu = vec![0.0_f64; nn];
    for n in 0..nn {
        dpr[n] = -(av(1, n + 1) * av(1, n + 1) * av(5, n + 1) * x[n]
            / (4.0_f64 * pi));
        rho[n] = av(1, n + 1) * av(5, n + 1) / (4.0_f64 * pi);
        xi[n] = y[n * iy];
        eta[n] = y[n * iy + 1] / ell;
        q[n] = av(1, n + 1) * libm_pow(x[n], 3.0_f64);
        uu[n] = av(4, n + 1) / x[n];
    }
    uu[0] = 0.0;
    let mut ci = vec![0.0_f64; nn];
    for n in 0..nn {
        // `delta3.d.o` +0x446..+0x486: `eta**2.*ell` is the destination of
        // the sum, which is the destination of `*rho`, and `x**2.` is the
        // destination of the last product; NaN `xi` and `eta` of different
        // payloads meet in the sum (#1606).
        ci[n] = f_mul_mesa(
            libm_pow(x[n], 2.0_f64),
            f_mul_mesa(
                f_add_mesa(
                    f_mul_mesa(libm_pow(eta[n], 2.0_f64), ell),
                    libm_pow(xi[n], 2.0_f64),
                ),
                rho[n],
            ),
        );
    }
    let (mut t1, mut t2, mut t3, mut t4) = (
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
    );
    let u1 = |n: usize| u[2 * n];
    let u2 = |n: usize| u[2 * n + 1];
    for n in 0..nn {
        let a = |i: usize| av(i, n + 1);
        t1[n] = u2(n) * (dpr[n] * uu[n] - rho[n] * freq * freq) * x[n] * x[n]
            + 2.0_f64 * u1(n) * (dpr[n] * uu[n] + rho[n] * freq * freq) * x[n];
        t1[n] = t1[n] * xi[n] * xi[n];
        t2[n] = f_sub_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        u2(n),
                        f_sub_mesa(
                            f_mul_mesa(ell, rho[n]),
                            f_div_mesa(
                                f_mul_mesa(
                                    f_mul_mesa(f_mul_mesa(freq, freq), rho[n]),
                                    a(2),
                                ),
                                a(1),
                            ),
                        ),
                    ),
                    freq,
                ),
                freq,
            ),
            f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            f_mul_mesa(
                                f_mul_mesa(2.0_f64, u1(n)),
                                libm_pow(freq, 4.0_f64),
                            ),
                            rho[n],
                        ),
                        a(2),
                    ),
                    a(1),
                ),
                x[n],
            ),
        );
        t2[n] = f_mul_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(t2[n], eta[n]), eta[n]), x[n]),
            x[n],
        );
        t3[n] = f_mul_mesa(
            f_mul_mesa(2.0_f64, u1(n)),
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(2.0_f64, dpr[n]), uu[n]),
                f_mul_mesa(f_mul_mesa(rho[n], freq), freq),
            ),
        );
        t3[n] = f_mul_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(t3[n], xi[n]), eta[n]), 3.0_f64),
            x[n],
        );
        t4[n] = f_add_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(u2(n), rho[n]), freq), freq),
            f_mul_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            u1(n),
                            f_div_mesa(
                                f_mul_mesa(2.0_f64, f_sub_mesa(a(4), a(2))),
                                x[n],
                            ),
                        ),
                        rho[n],
                    ),
                    freq,
                ),
                freq,
            ),
        );
        t4[n] = f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(f_mul_mesa(t4[n], eta[n]), eta[n]), x[n]),
                x[n],
            ),
            3.0_f64,
        );
    }
    t1[0] = 0.0;
    t2[0] = 0.0;
    t3[0] = 0.0;
    t4[0] = 0.0;
    let mut t1int = vec![0.0_f64; nn];
    let mut t2int = vec![0.0_f64; nn];
    let mut t3int = vec![0.0_f64; nn];
    let mut t4int = vec![0.0_f64; nn];
    let mut cint = vec![0.0_f64; nn];
    vinta(x, &t1, &mut t1int, nn, 1, 1);
    vinta(x, &t2, &mut t2int, nn, 1, 1);
    vinta(x, &t3, &mut t3int, nn, 1, 1);
    vinta(x, &t4, &mut t4int, nn, 1, 1);
    vinta(x, &ci, &mut cint, nn, 1, 1);
    let mut del3 = vec![0.0_f64; nn];
    for n in 0..nn {
        // The object accumulates `t1int + t2int + t3int` in `xmm1` and adds
        // it to `t4int` loaded in `xmm0` (`addsd xmm0, xmm1`, `delta3.d.o`
        // +0xde5), so `t4int` is the destination of the last add and a NaN
        // there wins over a NaN in the partial sum.
        let d = f_add_mesa(
            t4int[n],
            f_add_mesa(f_add_mesa(t1int[n], t2int[n]), t3int[n]),
        );
        // delta3.d.f:126: `-del3(n)/freq/.../omgrtp(n)*oms2` negates the
        // whole product (the reference object ends the chain with `xorpd`
        // on the sign bit), so a NaN from 0/0 at cint(1) = 0 is negated
        // after the division. Each step is one SSE2 scalar instruction in
        // the object's operand order, and the sign flip is an explicit bit
        // xor, so neither the compiler nor the platform decides the NaN bits
        // (#165).
        let mut v = f_div_mesa(d, freq);
        v = f_div_mesa(v, freq);
        v = f_div_mesa(v, 2.0_f64);
        v = f_div_mesa(v, cint[n]);
        v = f_div_mesa(v, omgrtp[n]);
        v = f_div_mesa(v, omgrtp[n]);
        // `cvtss2sd` loads `oms2` into `xmm0` and `mulsd xmm0, xmm1` multiplies
        // by `v`, so `oms2` is the destination (`delta3.d.o` +0xe6f).
        v = f_mul_mesa(oms2, v);
        del3[n] = f64::from_bits(v.to_bits() ^ 0x8000_0000_0000_0000);
    }
    let mut sl = vec![0.0_f64; nn];
    for n in 0..nn {
        sl[n] = f_div_mesa(
            f_mul_mesa(av(1, n + 1), libm_pow(x[n], 2.0_f64)),
            av(2, n + 1),
        );
        t1[n] = f_div_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    f_div_mesa(
                        f_mul_mesa(
                            f_mul_mesa(
                                f_mul_mesa(f64::from(4.0_f32 / 3.0_f32), x[n]),
                                x[n],
                            ),
                            x[n],
                        ),
                        q[n],
                    ),
                    omgrtp[n],
                ),
                omgrtp[n],
            ),
            oms2,
        );
        let sq = f_sqrt_mesa(sl[n]);
        t1[n] = f_div_mesa(t1[n], sq);
        t2[n] = f_div_mesa(1.0_f64, sq);
    }
    t1[0] = 0.0;
    t2[0] = 0.0;
    vinta(x, &t1, &mut t1int, nn, 1, 1);
    vinta(x, &t2, &mut t2int, nn, 1, 1);
    t1int[nn - 1] = f_mul_mesa(
        oms2,
        f_div_mesa(f_div_mesa(t1int[nn - 1], omgrtp[nn - 1]), omgrtp[nn - 1]),
    );
    let del3as_nn = f_div_mesa(t1int[nn - 1], t2int[nn - 1]);
    (del3, del3as_nn)
}

/// Outputs of [`rotker`].
#[derive(Debug, Clone, PartialEq)]
pub struct RotkerOutput {
    /// `beta` of `common/crot_split/`.
    pub beta: f64,
    /// `split(1..=3)` of `common/crot_split/` (`split(4)` is never set).
    pub split: [f64; 3],
    /// Kernel `w(1, 1..nn)`; empty when the routine returns before it.
    pub kernel: Vec<f64>,
    /// Record `(cs, nn, x, kernel)` that upstream writes to `idsrkr`.
    pub record_written: bool,
    /// Integral `w(3, 1..nn)` from `vinta` when `irotkr > 10` (`rotker.c.d.f:125`).
    pub integral: Vec<f64>,
    /// Updated `cs` (`cs(36) = beta`).
    pub cs: [f64; 50],
}

/// Rotational kernel and splitting (`rotker`,
/// `adipls/adipack.c/adipls/rotker.c.d.f:1-228`).
///
/// `irotkr` is `common/coutpt/` and `omgrtp` is `common/comgrp/`. The
/// `idiag = 1` file writes to units 77 and 78 are not reproduced. When
/// `el < 1.e-6` and `irotkr <= 10` upstream returns with `beta` and `split`
/// untouched; this function returns the supplied `beta_in` and zeros then.
///
/// # Errors
///
/// Propagates [`nrk`](crate::gensr_nrk::nrk) errors from [`uhx`] and [`sph`].
pub fn rotker(
    cs_in: &[f64; 50],
    x: &[f64],
    y: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    el: f64,
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
    irotkr: i32,
    beta_in: f64,
    delta2_state: &mut Delta2State,
) -> Result<RotkerOutput, AdiplsError> {
    let mut cs = *cs_in;
    let pi = pi_atan();
    let oms2 = oms2_single(&cs);
    let oms = f64::from(sqrtss_x86(oms2));
    let oms2 = f64::from(oms2);
    let mut out = RotkerOutput {
        beta: beta_in,
        split: [0.0; 3],
        kernel: Vec::new(),
        record_written: false,
        integral: Vec::new(),
        cs,
    };
    let (mut del2_nn, mut del3_nn) = (0.0_f64, 0.0_f64);
    let mut ell = 0.0_f64;
    let skip_to_777;
    if el < SP_1E_6 {
        if irotkr > 10 {
            out.beta = 0.0;
            out.split[0] = 0.0;
            if irotkr > 20 {
                skip_to_777 = true;
            } else {
                return Ok(out);
            }
        } else {
            return Ok(out);
        }
    } else {
        skip_to_777 = false;
    }
    let mut u = vec![0.0_f64; 2 * nn];
    let mut xis = vec![0.0_f64; 2 * nn];
    if !skip_to_777 {
        ell = el * (el + 1.0_f64);
        let mut fct = 1.0_f64 - 2.0_f64 / ell;
        let iw = 4_usize;
        let mut w = vec![0.0_f64; iw * nn];
        let wi = |i: usize, n: usize| (n - 1) * iw + i - 1;
        for n in 1..=nn {
            let y1 = y[(n - 1) * iy];
            let y2 = y[(n - 1) * iy + 1];
            w[wi(4, n)] =
                x[n - 1] * x[n - 1] * aa[(n - 1) * ia] * aa[(n - 1) * ia + 4];
            w[wi(3, n)] = y2 * y2 / ell;
            w[wi(1, n)] = w[wi(4, n)] * (y1 * y1 + w[wi(3, n)]);
            w[wi(2, n)] = y1 - y2 / ell;
            w[wi(2, n)] =
                w[wi(4, n)] * (w[wi(2, n)] * w[wi(2, n)] + fct * w[wi(3, n)]);
        }
        for k in 1..=2_usize {
            let k2 = k + 2;
            let a_copy = w.clone();
            vinta(x, &a_copy[k - 1..], &mut w[k2 - 1..], nn, iw, iw);
        }
        let beta = w[wi(4, nn)] / w[wi(3, nn)];
        out.beta = beta;
        fct = 1.0_f64 / w[wi(4, nn)];
        for n in 1..=nn {
            w[wi(1, n)] = fct * w[wi(2, n)];
        }
        cs[35] = beta;
        out.cs = cs;
        out.kernel = (1..=nn).map(|n| w[wi(1, n)]).collect();
        out.record_written = true;
        if irotkr > 10 {
            for n in 1..=nn {
                w[wi(2, n)] = w[wi(1, n)] * omgrtp[n - 1];
            }
            let a_copy = w.clone();
            vinta(x, &a_copy[1..], &mut w[2..], nn, iw, iw);
            out.split[0] = 1.0e6_f64 * beta * w[wi(3, nn)] / (2.0_f64 * pi);
            out.integral = (1..=nn).map(|n| w[wi(3, n)]).collect();
        }
        if irotkr <= 20 {
            return Ok(out);
        }
        uhx(&cs, x, &mut u, aa, omgrtp, ia, nn)?;
        sph(x, y, &mut xis, aa, omgrtp, el, sig, iy, ia, nn)?;
        if el > SP_1E_6 {
            let (del2, _del2as) = delta2(
                &cs,
                beta,
                x,
                y,
                &xis,
                aa,
                omgrtp,
                iy,
                ia,
                nn,
                el,
                delta2_state,
            );
            del2_nn = del2[nn - 1];
            let (del3, _del3as) =
                delta3(&cs, x, y, &u, aa, omgrtp, sig, iy, ia, nn, el);
            del3_nn = del3[nn - 1];
        }
    }
    // label 777
    let (del1, _del1as) = delta1(&cs, x, y, aa, omgrtp, iy, ia, nn, el);
    let freq = f_sqrt_mesa(sig);
    let on = omgrtp[nn - 1];
    let mut split2 = on * on / freq * del1[nn - 1] / oms
        + on * on / oms2 * freq * del3_nn * ell
            / (2.0_f64 * el - 1.0_f64)
            / (2.0_f64 * el + 3.0_f64)
            * oms;
    split2 = split2 * 1.0e6_f64 / (2.0_f64 * pi);
    let mut split3 = on * on / freq * del2_nn / oms
        - on * on / oms2 * freq * del3_nn * 3.0_f64
            / (2.0_f64 * el - 1.0_f64)
            / (2.0_f64 * el + 3.0_f64)
            * oms;
    split3 = split3 * 1.0e6_f64 / (2.0_f64 * pi);
    out.split[1] = split2;
    out.split[2] = split3;
    Ok(out)
}
