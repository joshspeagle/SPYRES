//! `interp_2d/private/akima760_db.f` and `akima760_sg.f` (Akima, ACM
//! algorithm 760): `do_RGBI3P`, `do_RGSF3P`, `RGPD3P`, `RGLCTN`, `RGPLNL`.

use super::{e11_3, Real};

/// `IDLT(3,4)` of `RGPD3P` (`akima760_db.f:403` DATA statement), as
/// `IDLT[jxy - 1][jpexy - 1]`.
const IDLT: [[i32; 4]; 3] = [[-3, -2, -1, 1], [-2, -1, 1, 2], [-1, 1, 2, 3]];

/// Maximum number of points per `RGLCTN`/`RGPLNL` call (`NIPIMX`).
const NIPIMX: usize = 51;

/// `1.0E-12` as written in the source: a default-real literal, widened to
/// `double precision` in the `_db` file.
fn eps12<T: Real>() -> T {
    T::c(f64::from(1.0e-12_f32))
}

/// `Z2F(XX1,XX2,ZZ0,ZZ1)` statement function (`akima760_db.f:417`).
fn z2f<T: Real>(xx1: T, xx2: T, zz0: T, zz1: T) -> T {
    (zz1 - zz0) * xx2 / xx1 + zz0
}

/// `Z3F(XX1,XX2,XX3,ZZ0,ZZ1,ZZ2)` statement function (`akima760_db.f:418`).
fn z3f<T: Real>(xx1: T, xx2: T, xx3: T, zz0: T, zz1: T, zz2: T) -> T {
    ((zz2 - zz0) * (xx3 - xx1) / xx2 - (zz1 - zz0) * (xx3 - xx2) / xx1)
        * (xx3 / (xx2 - xx1))
        + zz0
}

fn sq<T: Real>(x: T) -> T {
    x * x
}

/// `do_RGBI3P` (`akima760_db.f:1-162`): bivariate interpolation at `nip`
/// points. `wk` is `WK(3,NXD,NYD)`. Returns `ier`.
#[allow(clippy::too_many_arguments)]
pub fn do_rgbi3p<T: Real>(
    md: i32,
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    nip: usize,
    xi: &[T],
    yi: &[T],
    zi: &mut [T],
    wk: &mut [T],
) -> i32 {
    let mut inxi = [0_i32; NIPIMX];
    let mut inyi = [0_i32; NIPIMX];
    let ier;
    'err: {
        if nxd <= 1 {
            println!("\n*** RGBI3P Error 1: NXD = 1 or less");
            ier = 1;
            break 'err;
        }
        if nyd <= 1 {
            println!("\n*** RGBI3P Error 2: NYD = 1 or less");
            ier = 2;
            break 'err;
        }
        for ix in 2..=nxd {
            if xd[ix - 1] <= xd[ix - 2] {
                println!(
                    "\n*** RGBI3P Error 3: Identical XD values or XD values out of sequence\n    IX ={ix:6},  XD(IX) ={}",
                    e11_3(xd[ix - 1].to_f64())
                );
                ier = 3;
                break 'err;
            }
        }
        for iy in 2..=nyd {
            if yd[iy - 1] <= yd[iy - 2] {
                println!(
                    "\n*** RGBI3P Error 4: Identical YD values or YD values out of sequence\n    IY ={iy:6},  YD(IY) ={}",
                    e11_3(yd[iy - 1].to_f64())
                );
                ier = 4;
                break 'err;
            }
        }
        if nip == 0 {
            println!("\n*** RGBI3P Error 5: NIP = 0 or less");
            ier = 5;
            break 'err;
        }
        if md != 2 {
            rgpd3p(nxd, nyd, xd, yd, zd, wk);
        }
        let mut iip = 1;
        while iip <= nip {
            let nipi = (nip - (iip - 1)).min(NIPIMX);
            rglctn(
                nxd,
                nyd,
                xd,
                yd,
                nipi,
                &xi[iip - 1..],
                &yi[iip - 1..],
                &mut inxi,
                &mut inyi,
            );
            rgplnl(
                nxd,
                nyd,
                xd,
                yd,
                zd,
                wk,
                nipi,
                &xi[iip - 1..],
                &yi[iip - 1..],
                &inxi,
                &inyi,
                &mut zi[iip - 1..],
            );
            iip += NIPIMX;
        }
        return 0;
    }
    println!("    NXD ={nxd:5},  NYD ={nyd:5},  NIP ={nip:5}\n");
    ier
}

/// `do_RGSF3P` (`akima760_db.f:165-343`): surface fitting on a rectangular
/// output grid, `ZI(NXI,NYI)`. Returns `ier`.
#[allow(clippy::too_many_arguments)]
pub fn do_rgsf3p<T: Real>(
    md: i32,
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    nxi: usize,
    xi: &[T],
    nyi: usize,
    yi: &[T],
    zi: &mut [T],
    wk: &mut [T],
) -> i32 {
    let mut inxi = [0_i32; NIPIMX];
    let mut inyi = [0_i32; NIPIMX];
    let mut yii = [T::zero(); NIPIMX];
    let ier;
    'err: {
        if nxd <= 1 {
            println!("\n*** RGSF3P_db Error 1: NXD = 1 or less");
            ier = 1;
            break 'err;
        }
        if nyd <= 1 {
            println!("\n*** RGSF3P_db Error 2: NYD = 1 or less");
            ier = 2;
            break 'err;
        }
        for ix in 2..=nxd {
            if xd[ix - 1] <= xd[ix - 2] {
                println!(
                    "\n*** RGSF3P_db Error 3: Identical XD values or XD values out of sequence\n    IX ={ix:6},  XD(IX) ={}",
                    e11_3(xd[ix - 1].to_f64())
                );
                ier = 3;
                break 'err;
            }
        }
        for iy in 2..=nyd {
            if yd[iy - 1] <= yd[iy - 2] {
                println!(
                    "\n*** RGSF3P_db Error 4: Identical YD values or YD values out of sequence\n    IY ={iy:6},  YD(IY) ={}",
                    e11_3(yd[iy - 1].to_f64())
                );
                ier = 4;
                break 'err;
            }
        }
        if nxi == 0 {
            println!("\n*** RGSF3P_db Error 5: NXI = 0 or less");
            ier = 5;
            break 'err;
        }
        if nyi == 0 {
            println!("\n*** RGSF3P_db Error 6: NYI = 0 or less");
            ier = 6;
            break 'err;
        }
        if md != 2 {
            rgpd3p(nxd, nyd, xd, yd, zd, wk);
        }
        for iyi in 1..=nyi {
            for v in &mut yii {
                *v = yi[iyi - 1];
            }
            let mut ixi = 1;
            while ixi <= nxi {
                let nipi = (nxi - (ixi - 1)).min(NIPIMX);
                rglctn(
                    nxd,
                    nyd,
                    xd,
                    yd,
                    nipi,
                    &xi[ixi - 1..],
                    &yii,
                    &mut inxi,
                    &mut inyi,
                );
                rgplnl(
                    nxd,
                    nyd,
                    xd,
                    yd,
                    zd,
                    wk,
                    nipi,
                    &xi[ixi - 1..],
                    &yii,
                    &inxi,
                    &inyi,
                    &mut zi[(ixi - 1) + nxi * (iyi - 1)..],
                );
                ixi += NIPIMX;
            }
        }
        return 0;
    }
    println!("    NXD ={nxd:5},  NYD ={nyd:5},  NXI ={nxi:5},  NYI ={nyi:5}\n");
    ier
}

/// `RGPD3P` (`akima760_db.f:346-828`): partial derivatives `PDD(3,NXD,NYD)`
/// (`zx`, `zy`, `zxy`) at the data points.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn rgpd3p<T: Real>(
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    pdd: &mut [T],
) {
    let z = T::zero();
    let zdat =
        |ix: i32, iy: i32| zd[(ix as usize - 1) + nxd * (iy as usize - 1)];
    let (nxd_i, nyd_i) = (nxd as i32, nyd as i32);
    let nx0 = 4.max(nxd_i);
    let ny0 = 4.max(nyd_i);
    // XA(3,4) etc. stored as [k-1 + 3*(ipe-1)].
    let mut xa = [z; 12];
    let mut ya = [z; 12];
    let mut zi0a = [z; 12];
    let mut z0ia = [z; 12];
    let mut cxa = [z; 12];
    let mut cya = [z; 12];
    let (mut b00xa, mut b00ya, mut b01a, mut b10a) =
        ([z; 4], [z; 4], [z; 4], [z; 4]);
    let (mut sxa, mut sxxa, mut sya, mut syya) =
        ([z; 4], [z; 4], [z; 4], [z; 4]);
    let four = T::c(4.0);
    let half = T::c(0.5);
    let one = T::c(1.0);
    let eps = eps12::<T>();
    let two_i = T::int(2);
    for iy0 in 1..=nyd_i {
        for ix0 in 1..=nxd_i {
            let x0 = xd[ix0 as usize - 1];
            let y0 = yd[iy0 as usize - 1];
            let z00 = zdat(ix0, iy0);
            let mut smpef = T::c(0.0);
            let mut smwtf = T::c(0.0);
            let mut smpei = T::c(0.0);
            let mut smwti = T::c(0.0);
            for ipex in 1..=4_usize {
                let ix1 = ix0 + IDLT[0][ipex - 1];
                let ix2 = ix0 + IDLT[1][ipex - 1];
                let ix3 = ix0 + IDLT[2][ipex - 1];
                if ix1 < 1
                    || ix2 < 1
                    || ix3 < 1
                    || ix1 > nx0
                    || ix2 > nx0
                    || ix3 > nx0
                {
                    continue;
                }
                let x1 = xd[ix1 as usize - 1] - x0;
                let z10 = zdat(ix1, iy0);
                let (x2, x3, z20, z30);
                if nxd_i >= 4 {
                    x2 = xd[ix2 as usize - 1] - x0;
                    x3 = xd[ix3 as usize - 1] - x0;
                    z20 = zdat(ix2, iy0);
                    z30 = zdat(ix3, iy0);
                } else if nxd_i == 3 {
                    x2 = xd[ix2 as usize - 1] - x0;
                    z20 = zdat(ix2, iy0);
                    x3 = two_i * xd[2] - xd[1] - x0;
                    z30 = z3f(x1, x2, x3, z00, z10, z20);
                } else {
                    // NXD == 2
                    x2 = two_i * xd[1] - xd[0] - x0;
                    z20 = z2f(x1, x2, z00, z10);
                    x3 = two_i * xd[0] - xd[1] - x0;
                    z30 = z2f(x1, x3, z00, z10);
                }
                let dzx10 = (z10 - z00) / x1;
                let dzx20 = (z20 - z00) / x2;
                let dzx30 = (z30 - z00) / x3;
                let cx1 = x2 * x3 / ((x1 - x2) * (x1 - x3));
                let cx2 = x3 * x1 / ((x2 - x3) * (x2 - x1));
                let cx3 = x1 * x2 / ((x3 - x1) * (x3 - x2));
                let pezx = cx1 * dzx10 + cx2 * dzx20 + cx3 * dzx30;
                let sx = x1 + x2 + x3;
                let sz = z00 + z10 + z20 + z30;
                let sxx = x1 * x1 + x2 * x2 + x3 * x3;
                let sxz = x1 * z10 + x2 * z20 + x3 * z30;
                let dnm = four * sxx - sx * sx;
                let b00 = (sxx * sz - sx * sxz) / dnm;
                let b10 = (four * sxz - sx * sz) / dnm;
                let dz00 = z00 - b00;
                let dz10 = z10 - (b00 + b10 * x1);
                let dz20 = z20 - (b00 + b10 * x2);
                let dz30 = z30 - (b00 + b10 * x3);
                let volf = sq(dz00) + sq(dz10) + sq(dz20) + sq(dz30);
                let disf = sxx;
                let epsln = (sq(z00) + sq(z10) + sq(z20) + sq(z30)) * eps;
                if volf > epsln {
                    let wt = one / (volf * disf);
                    smpef = smpef + wt * pezx;
                    smwtf = smwtf + wt;
                } else {
                    smpei = smpei + pezx;
                    smwti = smwti + one;
                }
                let p = 3 * (ipex - 1);
                xa[p] = x1;
                xa[p + 1] = x2;
                xa[p + 2] = x3;
                zi0a[p] = z10;
                zi0a[p + 1] = z20;
                zi0a[p + 2] = z30;
                cxa[p] = cx1;
                cxa[p + 1] = cx2;
                cxa[p + 2] = cx3;
                sxa[ipex - 1] = sx;
                sxxa[ipex - 1] = sxx;
                b00xa[ipex - 1] = b00;
                b10a[ipex - 1] = b10;
            }
            let zxdi = if smwti < half {
                smpef.div_strict(smwtf)
            } else {
                smpei.div_strict(smwti)
            };
            smpef = T::c(0.0);
            smwtf = T::c(0.0);
            smpei = T::c(0.0);
            smwti = T::c(0.0);
            for ipey in 1..=4_usize {
                let iy1 = iy0 + IDLT[0][ipey - 1];
                let iy2 = iy0 + IDLT[1][ipey - 1];
                let iy3 = iy0 + IDLT[2][ipey - 1];
                if iy1 < 1
                    || iy2 < 1
                    || iy3 < 1
                    || iy1 > ny0
                    || iy2 > ny0
                    || iy3 > ny0
                {
                    continue;
                }
                let y1 = yd[iy1 as usize - 1] - y0;
                let z01 = zdat(ix0, iy1);
                let (y2, y3, z02, z03);
                if nyd_i >= 4 {
                    y2 = yd[iy2 as usize - 1] - y0;
                    y3 = yd[iy3 as usize - 1] - y0;
                    z02 = zdat(ix0, iy2);
                    z03 = zdat(ix0, iy3);
                } else if nyd_i == 3 {
                    y2 = yd[iy2 as usize - 1] - y0;
                    z02 = zdat(ix0, iy2);
                    y3 = two_i * yd[2] - yd[1] - y0;
                    z03 = z3f(y1, y2, y3, z00, z01, z02);
                } else {
                    y2 = two_i * yd[1] - yd[0] - y0;
                    z02 = z2f(y1, y2, z00, z01);
                    y3 = two_i * yd[0] - yd[1] - y0;
                    z03 = z2f(y1, y3, z00, z01);
                }
                let dzy01 = (z01 - z00) / y1;
                let dzy02 = (z02 - z00) / y2;
                let dzy03 = (z03 - z00) / y3;
                let cy1 = y2 * y3 / ((y1 - y2) * (y1 - y3));
                let cy2 = y3 * y1 / ((y2 - y3) * (y2 - y1));
                let cy3 = y1 * y2 / ((y3 - y1) * (y3 - y2));
                let pezy = cy1 * dzy01 + cy2 * dzy02 + cy3 * dzy03;
                let sy = y1 + y2 + y3;
                let sz = z00 + z01 + z02 + z03;
                let syy = y1 * y1 + y2 * y2 + y3 * y3;
                let syz = y1 * z01 + y2 * z02 + y3 * z03;
                let dnm = four * syy - sy * sy;
                let b00 = (syy * sz - sy * syz) / dnm;
                let b01 = (four * syz - sy * sz) / dnm;
                let dz00 = z00 - b00;
                let dz01 = z01 - (b00 + b01 * y1);
                let dz02 = z02 - (b00 + b01 * y2);
                let dz03 = z03 - (b00 + b01 * y3);
                let volf = sq(dz00) + sq(dz01) + sq(dz02) + sq(dz03);
                let disf = syy;
                let epsln = (sq(z00) + sq(z01) + sq(z02) + sq(z03)) * eps;
                if volf > epsln {
                    let wt = one / (volf * disf);
                    smpef = smpef + wt * pezy;
                    smwtf = smwtf + wt;
                } else {
                    smpei = smpei + pezy;
                    smwti = smwti + one;
                }
                let p = 3 * (ipey - 1);
                ya[p] = y1;
                ya[p + 1] = y2;
                ya[p + 2] = y3;
                z0ia[p] = z01;
                z0ia[p + 1] = z02;
                z0ia[p + 2] = z03;
                cya[p] = cy1;
                cya[p + 1] = cy2;
                cya[p + 2] = cy3;
                sya[ipey - 1] = sy;
                syya[ipey - 1] = syy;
                b00ya[ipey - 1] = b00;
                b01a[ipey - 1] = b01;
            }
            let zydi = if smwti < half {
                smpef.div_strict(smwtf)
            } else {
                smpei.div_strict(smwti)
            };
            smpef = T::c(0.0);
            smwtf = T::c(0.0);
            smpei = T::c(0.0);
            smwti = T::c(0.0);
            for ipex in 1..=4_usize {
                let ix1 = ix0 + IDLT[0][ipex - 1];
                let ix2 = ix0 + IDLT[1][ipex - 1];
                let ix3 = ix0 + IDLT[2][ipex - 1];
                if ix1 < 1
                    || ix2 < 1
                    || ix3 < 1
                    || ix1 > nx0
                    || ix2 > nx0
                    || ix3 > nx0
                {
                    continue;
                }
                let p = 3 * (ipex - 1);
                let (x1, x2, x3) = (xa[p], xa[p + 1], xa[p + 2]);
                let (z10, z20, z30) = (zi0a[p], zi0a[p + 1], zi0a[p + 2]);
                let (cx1, cx2, cx3) = (cxa[p], cxa[p + 1], cxa[p + 2]);
                let sx = sxa[ipex - 1];
                let sxx = sxxa[ipex - 1];
                let b00x = b00xa[ipex - 1];
                let b10 = b10a[ipex - 1];
                for ipey in 1..=4_usize {
                    let iy1 = iy0 + IDLT[0][ipey - 1];
                    let iy2 = iy0 + IDLT[1][ipey - 1];
                    let iy3 = iy0 + IDLT[2][ipey - 1];
                    if iy1 < 1
                        || iy2 < 1
                        || iy3 < 1
                        || iy1 > ny0
                        || iy2 > ny0
                        || iy3 > ny0
                    {
                        continue;
                    }
                    let q = 3 * (ipey - 1);
                    let (y1, y2, y3) = (ya[q], ya[q + 1], ya[q + 2]);
                    let (z01, z02, z03) = (z0ia[q], z0ia[q + 1], z0ia[q + 2]);
                    let (cy1, cy2, cy3) = (cya[q], cya[q + 1], cya[q + 2]);
                    let sy = sya[ipey - 1];
                    let syy = syya[ipey - 1];
                    let b00y = b00ya[ipey - 1];
                    let b01 = b01a[ipey - 1];
                    let (mut z11, mut z12, mut z13) = (z, z, z);
                    let (mut z21, mut z22, mut z23) = (z, z, z);
                    let (mut z31, mut z32, mut z33) = (z, z, z);
                    if nyd_i >= 4 {
                        z11 = zdat(ix1, iy1);
                        z12 = zdat(ix1, iy2);
                        z13 = zdat(ix1, iy3);
                        if nxd_i >= 4 {
                            z21 = zdat(ix2, iy1);
                            z22 = zdat(ix2, iy2);
                            z23 = zdat(ix2, iy3);
                            z31 = zdat(ix3, iy1);
                            z32 = zdat(ix3, iy2);
                            z33 = zdat(ix3, iy3);
                        } else if nxd_i == 3 {
                            z21 = zdat(ix2, iy1);
                            z22 = zdat(ix2, iy2);
                            z23 = zdat(ix2, iy3);
                            z31 = z3f(x1, x2, x3, z01, z11, z21);
                            z32 = z3f(x1, x2, x3, z02, z12, z22);
                            z33 = z3f(x1, x2, x3, z03, z13, z23);
                        } else if nxd_i == 2 {
                            z21 = z2f(x1, x2, z01, z11);
                            z22 = z2f(x1, x2, z02, z12);
                            z23 = z2f(x1, x2, z03, z13);
                            z31 = z2f(x1, x3, z01, z11);
                            z32 = z2f(x1, x3, z02, z12);
                            z33 = z2f(x1, x3, z03, z13);
                        }
                    } else if nyd_i == 3 {
                        z11 = zdat(ix1, iy1);
                        z12 = zdat(ix1, iy2);
                        z13 = z3f(y1, y2, y3, z10, z11, z12);
                        if nxd_i >= 4 {
                            z21 = zdat(ix2, iy1);
                            z22 = zdat(ix2, iy2);
                            z31 = zdat(ix3, iy1);
                            z32 = zdat(ix3, iy2);
                        } else if nxd_i == 3 {
                            z21 = zdat(ix2, iy1);
                            z22 = zdat(ix2, iy2);
                            z31 = z3f(x1, x2, x3, z01, z11, z21);
                            z32 = z3f(x1, x2, x3, z02, z12, z22);
                        } else if nxd_i == 2 {
                            z21 = z2f(x1, x2, z01, z11);
                            z22 = z2f(x1, x2, z02, z12);
                            z31 = z2f(x1, x3, z01, z11);
                            z32 = z2f(x1, x3, z02, z12);
                        }
                        z23 = z3f(y1, y2, y3, z20, z21, z22);
                        z33 = z3f(y1, y2, y3, z30, z31, z32);
                    } else if nyd_i == 2 {
                        z11 = zdat(ix1, iy1);
                        z12 = z2f(y1, y2, z10, z11);
                        z13 = z2f(y1, y3, z10, z11);
                        if nxd_i >= 4 {
                            z21 = zdat(ix2, iy1);
                            z31 = zdat(ix3, iy1);
                        } else if nxd_i == 3 {
                            z21 = zdat(ix2, iy1);
                            z31 = z3f(x1, x2, x3, z01, z11, z21);
                        } else if nxd_i == 2 {
                            z21 = z2f(x1, x2, z01, z11);
                            z31 = z2f(x1, x3, z01, z11);
                        }
                        z22 = z2f(y1, y2, z20, z21);
                        z23 = z2f(y1, y3, z20, z21);
                        z32 = z2f(y1, y2, z30, z31);
                        z33 = z2f(y1, y3, z30, z31);
                    }
                    let dzxy11 = (z11 - z10 - z01 + z00) / (x1 * y1);
                    let dzxy12 = (z12 - z10 - z02 + z00) / (x1 * y2);
                    let dzxy13 = (z13 - z10 - z03 + z00) / (x1 * y3);
                    let dzxy21 = (z21 - z20 - z01 + z00) / (x2 * y1);
                    let dzxy22 = (z22 - z20 - z02 + z00) / (x2 * y2);
                    let dzxy23 = (z23 - z20 - z03 + z00) / (x2 * y3);
                    let dzxy31 = (z31 - z30 - z01 + z00) / (x3 * y1);
                    let dzxy32 = (z32 - z30 - z02 + z00) / (x3 * y2);
                    let dzxy33 = (z33 - z30 - z03 + z00) / (x3 * y3);
                    let pezxy = cx1
                        * (cy1 * dzxy11 + cy2 * dzxy12 + cy3 * dzxy13)
                        + cx2 * (cy1 * dzxy21 + cy2 * dzxy22 + cy3 * dzxy23)
                        + cx3 * (cy1 * dzxy31 + cy2 * dzxy32 + cy3 * dzxy33);
                    let b00 = (b00x + b00y) / T::c(2.0);
                    let sxy = sx * sy;
                    let sxxy = sxx * sy;
                    let sxyy = sx * syy;
                    let sxxyy = sxx * syy;
                    let sxyz = x1 * (y1 * z11 + y2 * z12 + y3 * z13)
                        + x2 * (y1 * z21 + y2 * z22 + y3 * z23)
                        + x3 * (y1 * z31 + y2 * z32 + y3 * z33);
                    let b11 =
                        (sxyz - b00 * sxy - b10 * sxxy - b01 * sxyy) / sxxyy;
                    let dz00 = z00 - b00;
                    let dz01 = z01 - (b00 + b01 * y1);
                    let dz02 = z02 - (b00 + b01 * y2);
                    let dz03 = z03 - (b00 + b01 * y3);
                    let dz10 = z10 - (b00 + b10 * x1);
                    let dz11 = z11 - (b00 + b01 * y1 + x1 * (b10 + b11 * y1));
                    let dz12 = z12 - (b00 + b01 * y2 + x1 * (b10 + b11 * y2));
                    let dz13 = z13 - (b00 + b01 * y3 + x1 * (b10 + b11 * y3));
                    let dz20 = z20 - (b00 + b10 * x2);
                    let dz21 = z21 - (b00 + b01 * y1 + x2 * (b10 + b11 * y1));
                    let dz22 = z22 - (b00 + b01 * y2 + x2 * (b10 + b11 * y2));
                    let dz23 = z23 - (b00 + b01 * y3 + x2 * (b10 + b11 * y3));
                    let dz30 = z30 - (b00 + b10 * x3);
                    let dz31 = z31 - (b00 + b01 * y1 + x3 * (b10 + b11 * y1));
                    let dz32 = z32 - (b00 + b01 * y2 + x3 * (b10 + b11 * y2));
                    let dz33 = z33 - (b00 + b01 * y3 + x3 * (b10 + b11 * y3));
                    let volf = sq(dz00)
                        + sq(dz01)
                        + sq(dz02)
                        + sq(dz03)
                        + sq(dz10)
                        + sq(dz11)
                        + sq(dz12)
                        + sq(dz13)
                        + sq(dz20)
                        + sq(dz21)
                        + sq(dz22)
                        + sq(dz23)
                        + sq(dz30)
                        + sq(dz31)
                        + sq(dz32)
                        + sq(dz33);
                    let disf = sxx * syy;
                    let epsln = (sq(z00)
                        + sq(z01)
                        + sq(z02)
                        + sq(z03)
                        + sq(z10)
                        + sq(z11)
                        + sq(z12)
                        + sq(z13)
                        + sq(z20)
                        + sq(z21)
                        + sq(z22)
                        + sq(z23)
                        + sq(z30)
                        + sq(z31)
                        + sq(z32)
                        + sq(z33))
                        * eps;
                    if volf > epsln {
                        let wt = one / (volf * disf);
                        smpef = smpef + wt * pezxy;
                        smwtf = smwtf + wt;
                    } else {
                        smpei = smpei + pezxy;
                        smwti = smwti + one;
                    }
                }
            }
            let zxydi = if smwti < half {
                smpef / smwtf
            } else {
                smpei / smwti
            };
            let base = 3 * ((ix0 as usize - 1) + nxd * (iy0 as usize - 1));
            pdd[base] = zxdi;
            pdd[base + 1] = zydi;
            pdd[base + 2] = zxydi;
        }
    }
}

/// `RGLCTN` (`akima760_db.f:831-965`): locates `nip` points in the grid.
#[allow(clippy::too_many_arguments)]
pub fn rglctn<T: Real>(
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    nip: usize,
    xi: &[T],
    yi: &[T],
    inxi: &mut [i32],
    inyi: &mut [i32],
) {
    let (nxd_i, nyd_i) = (nxd as i32, nyd as i32);
    // IXD and IYD keep their values from one point to the next.
    let mut ixd = 0_i32;
    let mut iyd = 0_i32;
    for iip in 1..=nip {
        let xii = xi[iip - 1];
        let yii = yi[iip - 1];
        let nintx = if iip == 1 {
            true
        } else if ixd == 0 {
            xii > xd[0]
        } else if ixd < nxd_i {
            xii < xd[ixd as usize - 1] || xii > xd[ixd as usize]
        } else {
            xii < xd[nxd - 1]
        };
        if nintx {
            if xii <= xd[0] {
                ixd = 0;
            } else if xii < xd[nxd - 1] {
                let mut imn = 1_i32;
                let mut imx = nxd_i;
                let mut imd = i32::midpoint(imn, imx);
                loop {
                    if xii >= xd[imd as usize - 1] {
                        imn = imd;
                    } else {
                        imx = imd;
                    }
                    imd = i32::midpoint(imn, imx);
                    if imd <= imn {
                        break;
                    }
                }
                ixd = imd;
            } else {
                ixd = nxd_i;
            }
        }
        inxi[iip - 1] = ixd;
        let ninty = if iip == 1 {
            true
        } else if iyd == 0 {
            yii > yd[0]
        } else if iyd < nyd_i {
            yii < yd[iyd as usize - 1] || yii > yd[iyd as usize]
        } else {
            yii < yd[nyd - 1]
        };
        if ninty {
            if yii <= yd[0] {
                iyd = 0;
            } else if yii < yd[nyd - 1] {
                let mut imn = 1_i32;
                let mut imx = nyd_i;
                let mut imd = i32::midpoint(imn, imx);
                loop {
                    if yii >= yd[imd as usize - 1] {
                        imn = imd;
                    } else {
                        imx = imd;
                    }
                    imd = i32::midpoint(imn, imx);
                    if imd <= imn {
                        break;
                    }
                }
                iyd = imd;
            } else {
                iyd = nyd_i;
            }
        }
        inyi[iip - 1] = iyd;
    }
}

/// `RGPLNL` (`akima760_db.f:969-1217`): polynomial evaluation at `nip`
/// located points.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_late_init
)]
pub fn rgplnl<T: Real>(
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    pdd: &[T],
    nip: usize,
    xi: &[T],
    yi: &[T],
    inxi: &[i32],
    inyi: &[i32],
    zi: &mut [T],
) {
    let z = T::zero();
    let (nxd_i, nyd_i) = (nxd as i32, nyd as i32);
    let zdat =
        |ix: i32, iy: i32| zd[(ix as usize - 1) + nxd * (iy as usize - 1)];
    let pd = |k: usize, ix: i32, iy: i32| {
        pdd[(k - 1) + 3 * ((ix as usize - 1) + nxd * (iy as usize - 1))]
    };
    let (two, three, six) = (T::c(2.0), T::c(3.0), T::c(6.0));
    // All of these keep their values across points (Fortran SAVE-like
    // locals of a single call).
    let (mut x0, mut y0, mut z00, mut zx00, mut zy00, mut zxy00) =
        (z, z, z, z, z, z);
    let (mut dx, mut dxsq, mut dy, mut dysq) = (z, z, z, z);
    let (mut p00, mut p01, mut p02, mut p03) = (z, z, z, z);
    let (mut p10, mut p11, mut p12, mut p13) = (z, z, z, z);
    let (mut p20, mut p21, mut p22, mut p23) = (z, z, z, z);
    let (mut p30, mut p31, mut p32, mut p33) = (z, z, z, z);
    let (mut ixd0, mut iyd0) = (0_i32, 0_i32);
    let (mut ixdi, mut iydi) = (0_i32, 0_i32);
    for iip in 1..=nip {
        let xii = xi[iip - 1];
        let yii = yi[iip - 1];
        let (ixdipv, iydipv) = if iip == 1 { (-1, -1) } else { (ixdi, iydi) };
        ixdi = inxi[iip - 1];
        iydi = inyi[iip - 1];
        let changed = ixdi != ixdipv || iydi != iydipv;
        if changed {
            ixd0 = 1.max(ixdi);
            iyd0 = 1.max(iydi);
            x0 = xd[ixd0 as usize - 1];
            y0 = yd[iyd0 as usize - 1];
            z00 = zdat(ixd0, iyd0);
            zx00 = pd(1, ixd0, iyd0);
            zy00 = pd(2, ixd0, iyd0);
            zxy00 = pd(3, ixd0, iyd0);
        }
        let x_in = ixdi > 0 && ixdi < nxd_i;
        let y_in = iydi > 0 && iydi < nyd_i;
        let zii;
        if x_in && y_in {
            if changed {
                let ixd1 = ixd0 + 1;
                dx = xd[ixd1 as usize - 1] - x0;
                dxsq = dx * dx;
                let iyd1 = iyd0 + 1;
                dy = yd[iyd1 as usize - 1] - y0;
                dysq = dy * dy;
                let z10 = zdat(ixd1, iyd0);
                let z01 = zdat(ixd0, iyd1);
                let z11 = zdat(ixd1, iyd1);
                let zx10 = pd(1, ixd1, iyd0);
                let zx01 = pd(1, ixd0, iyd1);
                let zx11 = pd(1, ixd1, iyd1);
                let zy10 = pd(2, ixd1, iyd0);
                let zy01 = pd(2, ixd0, iyd1);
                let zy11 = pd(2, ixd1, iyd1);
                let zxy10 = pd(3, ixd1, iyd0);
                let zxy01 = pd(3, ixd0, iyd1);
                let zxy11 = pd(3, ixd1, iyd1);
                let z0dx = (z10 - z00) / dx;
                let z1dx = (z11 - z01) / dx;
                let z0dy = (z01 - z00) / dy;
                let z1dy = (z11 - z10) / dy;
                let zx0dy = (zx01 - zx00) / dy;
                let zx1dy = (zx11 - zx10) / dy;
                let zy0dx = (zy10 - zy00) / dx;
                let zy1dx = (zy11 - zy01) / dx;
                let zdxdy = (z1dy - z0dy) / dx;
                let _ = z1dx;
                let a = zdxdy - zx0dy - zy0dx + zxy00;
                let b = zx1dy - zx0dy - zxy10 + zxy00;
                let c = zy1dx - zy0dx - zxy01 + zxy00;
                let d = zxy11 - zxy10 - zxy01 + zxy00;
                p00 = z00;
                p01 = zy00;
                p02 = (two * (z0dy - zy00) + z0dy - zy01) / dy;
                p03 = (-(two * z0dy) + zy01 + zy00) / dysq;
                p10 = zx00;
                p11 = zxy00;
                p12 = (two * (zx0dy - zxy00) + zx0dy - zxy01) / dy;
                p13 = (-(two * zx0dy) + zxy01 + zxy00) / dysq;
                p20 = (two * (z0dx - zx00) + z0dx - zx10) / dx;
                p21 = (two * (zy0dx - zxy00) + zy0dx - zxy10) / dx;
                p22 = (three * (three * a - b - c) + d) / (dx * dy);
                p23 = (-(six * a) + two * b + three * c - d) / (dx * dysq);
                p30 = (-(two * z0dx) + zx10 + zx00) / dxsq;
                p31 = (-(two * zy0dx) + zxy10 + zxy00) / dxsq;
                p32 = (-(six * a) + three * b + two * c - d) / (dxsq * dy);
                p33 = (two * (two * a - b - c) + d) / (dxsq * dysq);
            }
            let u = xii - x0;
            let v = yii - y0;
            let q0 = p00 + v * (p01 + v * (p02 + v * p03));
            let q1 = p10 + v * (p11 + v * (p12 + v * p13));
            let q2 = p20 + v * (p21 + v * (p22 + v * p23));
            let q3 = p30 + v * (p31 + v * (p32 + v * p33));
            zii = q0 + u * (q1 + u * (q2 + u * q3));
        } else if x_in && !y_in {
            if changed {
                let ixd1 = ixd0 + 1;
                dx = xd[ixd1 as usize - 1] - x0;
                dxsq = dx * dx;
                let z10 = zdat(ixd1, iyd0);
                let zx10 = pd(1, ixd1, iyd0);
                let zy10 = pd(2, ixd1, iyd0);
                let zxy10 = pd(3, ixd1, iyd0);
                let z0dx = (z10 - z00) / dx;
                let zy0dx = (zy10 - zy00) / dx;
                p00 = z00;
                p01 = zy00;
                p10 = zx00;
                p11 = zxy00;
                p20 = (two * (z0dx - zx00) + z0dx - zx10) / dx;
                p21 = (two * (zy0dx - zxy00) + zy0dx - zxy10) / dx;
                p30 = (-(two * z0dx) + zx10 + zx00) / dxsq;
                p31 = (-(two * zy0dx) + zxy10 + zxy00) / dxsq;
            }
            let u = xii - x0;
            let v = yii - y0;
            let q0 = p00 + v * p01;
            let q1 = p10 + v * p11;
            let q2 = p20 + v * p21;
            let q3 = p30 + v * p31;
            zii = q0 + u * (q1 + u * (q2 + u * q3));
        } else if !x_in && y_in {
            if changed {
                let iyd1 = iyd0 + 1;
                dy = yd[iyd1 as usize - 1] - y0;
                dysq = dy * dy;
                let z01 = zdat(ixd0, iyd1);
                let zx01 = pd(1, ixd0, iyd1);
                let zy01 = pd(2, ixd0, iyd1);
                let zxy01 = pd(3, ixd0, iyd1);
                let z0dy = (z01 - z00) / dy;
                let zx0dy = (zx01 - zx00) / dy;
                p00 = z00;
                p01 = zy00;
                p02 = (two * (z0dy - zy00) + z0dy - zy01) / dy;
                p03 = (-(two * z0dy) + zy01 + zy00) / dysq;
                p10 = zx00;
                p11 = zxy00;
                p12 = (two * (zx0dy - zxy00) + zx0dy - zxy01) / dy;
                p13 = (-(two * zx0dy) + zxy01 + zxy00) / dysq;
            }
            let u = xii - x0;
            let v = yii - y0;
            let q0 = p00 + v * (p01 + v * (p02 + v * p03));
            let q1 = p10 + v * (p11 + v * (p12 + v * p13));
            zii = q0 + u * q1;
        } else {
            if changed {
                p00 = z00;
                p01 = zy00;
                p10 = zx00;
                p11 = zxy00;
            }
            let u = xii - x0;
            let v = yii - y0;
            let q0 = p00 + v * p01;
            let q1 = p10 + v * p11;
            zii = q0 + u * q1;
        }
        zi[iip - 1] = zii;
    }
    let _ = (dx, dxsq, dy, dysq);
}
