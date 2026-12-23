// SPDX-License-Identifier: GPL-3.0-or-later
//! Saha-Boltzmann ionization balance from `stella/vladsf/sahaeqn.f` (`#172`).

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc
)]

use spyres_math::crlibm::{exp_rn, pow_rn};

use crate::pfsaha::pfsaha;
use crate::sahaeqn_tables::{IONPOT, IONPOT_H_MINUS, JC, JG};
use crate::xronf_math::dmach;

/// Solve the Saha-Boltzmann equation for element `z` (`sahaeqn.f:9-524`).
///
/// `fraction` and `partition` have length at least `maxion + 1` (0-indexed so
/// `fraction[0]` holds H- when `z == 1` and `fraction[1..=maxion]` hold ions
/// starting from the returned 1-based `firstion`).
///
/// Preserves upstream override `sahacoef = 4.828724981518439e15`
/// (`sahaeqn.f:383`; `#2145`) verbatim.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sahaeqn(
    tempflag: i32,
    kurucz: bool,
    press: f64,
    temp: f64,
    eden: f64,
    z: i32,
    maxion: usize,
    fraction: &mut [f64],
    partition: &mut [f64],
) -> i32 {
    const BCEV: f64 = 8.617_064e-05;
    // Upstream override at `sahaeqn.f:381-383` (#2145).
    const SAHACOEF: f64 = 4.828_724_981_518_439e+15;

    let saha = SAHACOEF * pow_rn(temp, 1.5) / eden;
    let bctev = BCEV * temp;
    let bctevinv = 1.0 / bctev;
    let smallnum = dmach(2);

    let z_u = z as usize;
    let n_init = maxion.min(z_u + 1);
    for i in 1..=n_init {
        fraction[i] = 0.0;
        partition[i] = 1.0;
    }

    if z > 30 {
        let m = maxion.min(6) as i32;
        pfsaha(z, m, 12, temp, press, eden, &mut fraction[1..=6]);
        pfsaha(z, m, 13, temp, press, eden, &mut partition[1..=6]);
        return 1;
    }

    let mut frac = [0.0_f64; 101];
    let mut partit = [0.0_f64; 101];
    let mut pf_tmp = [0.0_f64; 6];
    frac[1] = 1.0;
    let ipos = (z_u * (z_u - 1)) / 2;

    if kurucz {
        pfsaha(z, 1, 3, temp, press, eden, &mut pf_tmp);
        partit[1] = pf_tmp[0];
    } else if tempflag == 0 {
        partit[1] = 2.0 * JG[ipos] + 1.0;
    } else {
        partit[1] = 2.0 * JC[ipos] + 1.0;
    }

    let mut i_end = z_u + 2;
    for i in 2..=(z_u + 1) {
        if i < z_u + 1 {
            if kurucz && i < 7 {
                let ion_i32 = i32::try_from(i).expect("ion fits i32");
                pfsaha(z, ion_i32, 3, temp, press, eden, &mut pf_tmp);
                partit[i] = pf_tmp[0];
            } else if tempflag == 0 {
                partit[i] = 2.0 * JG[ipos + i - 1] + 1.0;
            } else {
                partit[i] = 2.0 * JC[ipos + i - 1] + 1.0;
            }
        } else {
            partit[i] = 1.0;
        }
        frac[i] = saha * exp_rn(-IONPOT[ipos + i - 2] * bctevinv) * partit[i]
            / partit[i - 1];
        if frac[i] < smallnum {
            i_end = i;
            break;
        }
    }
    let icutoff = i_end - 1;

    let mut imax = 1usize;
    for (i, &val) in frac[..=icutoff].iter().enumerate().skip(2) {
        if val > 1.0 {
            imax = i;
        }
    }

    let mut sum = 1.0;
    let mut power = 1.0;
    for val in &mut frac[(imax + 1)..=icutoff] {
        power *= *val;
        *val = power;
        sum += *val;
    }

    for i in 1..imax {
        frac[i] = 1.0 / frac[i + 1];
    }
    let mut power = 1.0;
    for k in 1..imax {
        let i = imax - k;
        power *= frac[i];
        frac[i] = power;
        sum += frac[i];
    }

    frac[imax] = 1.0 / sum;
    let fmax = frac[imax];
    for val in &mut frac[1..imax] {
        *val *= fmax;
    }
    for val in &mut frac[(imax + 1)..=icutoff] {
        *val *= fmax;
    }

    let firstion = if icutoff > maxion {
        let mut im = 1usize;
        for i in 2..=icutoff {
            if frac[i] > frac[im] {
                im = i;
            }
        }
        let mut i1 = im;
        let mut i2 = im;
        for _ in 2..=n_init {
            if i1 > 1 {
                if i2 < z_u + 1 {
                    if frac[i1 - 1] > frac[i2 + 1] {
                        i1 -= 1;
                    } else {
                        i2 += 1;
                    }
                } else {
                    i1 -= 1;
                }
            } else {
                i2 += 1;
            }
        }
        i1
    } else {
        1
    };

    let upper = (firstion + maxion - 1).min(icutoff);
    for i in firstion..=upper {
        fraction[i - firstion + 1] = frac[i];
        partition[i - firstion + 1] = partit[i];
    }

    if z == 1 {
        fraction[0] = exp_rn(IONPOT_H_MINUS * bctevinv) / saha * 0.5;
    }

    i32::try_from(firstion).expect("firstion fits i32")
}
