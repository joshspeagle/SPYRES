// SPDX-License-Identifier: GPL-3.0-or-later
//! Plasma electrostatic screening (`no_screening`, `salpeter_screening`,
//! `extended_screening`, and `chugunov_screening`) ported from
//! `rates/private/screen.f90` and `rates/private/screen5.f90`.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{ONE_THIRD, TWO_13};

use crate::screen_chugunov::screen_chugunov;
use crate::types::{ScreenEval, ScreeningMode};

/// Evaluates plasma electrostatic screening for a reacting pair `(a1, z1)` +
/// `(a2, z2)` at `(temp, den, zbar, abar, z2bar)` under the specified
/// [`ScreeningMode`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn screen_pair(
    mode: ScreeningMode,
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
    a1: f64,
    z1: f64,
    a2: f64,
    z2: f64,
) -> ScreenEval {
    if mode == ScreeningMode::NoScreening || zbar == 0.0 {
        return ScreenEval::UNSCREENED;
    }
    match mode {
        ScreeningMode::NoScreening => ScreenEval::UNSCREENED,
        ScreeningMode::Salpeter => {
            screen_salpeter(temp, den, zbar, abar, z2bar, z1, z2)
        }
        ScreeningMode::Extended => {
            screen_extended(temp, den, zbar, abar, z2bar, a1, z1, a2, z2)
        }
        ScreeningMode::Chugunov => {
            screen_chugunov(temp, den, zbar, abar, a1, z1, a2, z2)
        }
    }
}

/// Evaluates Salpeter (1954) weak plasma screening (`rates_salpeter_screening`
/// in `rates/public/rates_lib.f90:705-727`).
#[must_use]
pub fn screen_salpeter(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
    z1: f64,
    z2: f64,
) -> ScreenEval {
    let zeta = (z2bar + zbar) / abar;
    let lnf = 1.88e8 * z1 * z2 * (den * zeta / (temp * temp * temp)).sqrt();
    let dlnf_dd = lnf / (2.0 * den);
    let dlnf_dt = (-lnf * 3.0) / (2.0 * temp);
    let scor = spyres_math::exp(lnf);
    let dscor_dd = scor * dlnf_dd;
    let dscor_dt = scor * dlnf_dt;
    ScreenEval {
        scor,
        dscor_dt,
        dscor_dd,
    }
}

/// Computes reaction charge/mass screening geometry constants matching
/// `screen5_init_AZ_info` (`rates/private/screen5.f90:30-68`).
///
/// Returns `(zs13, zhat, zhat2, lzav, aznut, zs13inv)`.
#[must_use]
pub fn screen5_init_az_info(
    a1: f64,
    z1: f64,
    a2: f64,
    z2: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    if z1 <= 0.0 || z2 <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let z12 = z1 + z2;
    let zs13 = spyres_math::pow(z12, ONE_THIRD);
    let zs13inv = 1.0 / zs13;
    // `screen5.f90:63-64` (`screen5.o:0x926`/`0x94a`, `0x97d`/`0x9a2`:
    // `subsd pow,acc`, left to right). `z1 = z2 = +Inf` makes `Inf - Inf`, a
    // created NaN whose x86 bits are selected explicitly (#1606).
    let zhat = spyres_math::f_sub_mesa(
        spyres_math::f_sub_mesa(
            spyres_math::pow(z12, 5.0 / 3.0),
            spyres_math::pow(z1, 5.0 / 3.0),
        ),
        spyres_math::pow(z2, 5.0 / 3.0),
    );
    let zhat2 = spyres_math::f_sub_mesa(
        spyres_math::f_sub_mesa(
            spyres_math::pow(z12, 5.0 / 12.0),
            spyres_math::pow(z1, 5.0 / 12.0),
        ),
        spyres_math::pow(z2, 5.0 / 12.0),
    );
    // `screen5.f90:65` (`screen5.o:0x9bc`: `maxsd .LC27(1e-99),%xmm0`, `#1148`, `#1244`).
    let lzav =
        (5.0 / 3.0) * spyres_math::log(f_max_mesa(z1 * z2 / z12, 1.0e-99));
    let aznut =
        spyres_math::pow(z1 * z1 * z2 * z2 * a1 * a2 / (a1 + a2), ONE_THIRD);
    (zs13, zhat, zhat2, lzav, aznut, zs13inv)
}

/// `screen_init_AZ_info` (`rates/public/rates_lib.f90:610-621`): the
/// [`screen5_init_az_info`] values `(zs13, zhat, zhat2, lzav, aznut,
/// zs13inv)` for the pair `(a1, z1)`, `(a2, z2)`.
///
/// Upstream first returns when the `ierr` it was passed is non-zero
/// (`:618`); its one caller, `screening_pair`, sets `ierr = 0` first
/// (`net/private/net_screen.f90:172`), so the values are always computed.
#[must_use]
pub fn screen_init_az_info(
    a1: f64,
    z1: f64,
    a2: f64,
    z2: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    screen5_init_az_info(a1, z1, a2, z2)
}

/// Evaluates Graboske et al. (1973), Alastuey & Jancovici (1978), and Itoh et
/// al. (1979) weak-intermediate-strong plasma screening (`fxt_screen5` in
/// `rates/private/screen.f90:46-99` and `rates/private/screen5.f90:61-386`).
///
/// Every `+`, `-`, `*`, `/` and `sqrt` goes through the x86 helpers in the
/// reference objects' operand order (destination first), so a created or
/// propagated `NaN` carries the x86 bits on every host (#1606). The operand
/// order is that of `screen.o` `do_screen_set_context` for the context part
/// and `screen5.o` `fxt_screen5` for the rest; gfortran commutes operands and
/// folds `x + (-y)` into `x - y`, which changes only `NaN` bits, never values.
#[must_use]
#[allow(clippy::too_many_arguments, clippy::float_cmp)]
pub fn screen_extended(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
    a1: f64,
    z1: f64,
    a2: f64,
    z2: f64,
) -> ScreenEval {
    use spyres_math::{
        f_add_mesa as fa, f_div_mesa as fd, f_mul_mesa as fm,
        f_sqrt_mesa as fsqrt, f_sub_mesa as fs,
    };
    const CO2: f64 = ONE_THIRD * 4.248_719e3;
    const FACT: f64 = TWO_13;

    if z1 <= 0.0 || z2 <= 0.0 {
        return ScreenEval::UNSCREENED;
    }

    // `screen.f90:68-98` (`screen.o` offsets).
    let ytot = fd(1.0, abar); // :b7
    let rr = fm(den, ytot); // :e9
    let tempi = fd(1.0, temp); // :e5
    let dtempidt = -fm(tempi, tempi); // :108, :10c
    let deni = fd(1.0, den); // :fc
    let z2z = fa(z2bar, zbar); // :218
    let pp = fsqrt(fm(fm(rr, tempi), z2z)); // :214, :235, :23a
    let qq_p = fm(fd(0.5, pp), z2z); // :23e, :250
    let dppdt = fm(fm(rr, qq_p), dtempidt); // :25e, :277
    let dppdd = fm(fm(ytot, qq_p), tempi); // :269, :27c
    let tempi_q = fm(tempi, 1.88e8); // :272
    let qlam0z = fm(pp, tempi_q); // :281
    let qlam0zdt = fm(fa(fm(pp, dtempidt), fm(dppdt, tempi)), 1.88e8); // :24c, :28b, :2ac, :2b1
    let qlam0zdd = fm(dppdd, tempi_q); // :29a
    let taufac = fm(spyres_math::pow(tempi, ONE_THIRD), CO2); // :2c2, :2d1
    let taufacdt = -fm(fm(ONE_THIRD, taufac), tempi); // :303, :30e, :312
    let xni = spyres_math::pow(fm(rr, zbar), ONE_THIRD); // :2fe, :325
    let dxnidd = fm(fm(ONE_THIRD, xni), deni); // :370, :382
    let tempi_a = fm(tempi, 2.27493e5); // :37e
    let aa = fm(xni, tempi_a); // :3a9
    let daadt = fm(fm(dtempidt, 2.27493e5), xni); // :388, :3b5
    let daadd = fm(dxnidd, tempi_a); // :3a0

    let (zs13, zhat, zhat2, lzav, aznut, zs13inv) =
        screen5_init_az_info(a1, z1, a2, z2);

    // `screen5.f90:187-218` (`screen5.o` offsets from here on).
    let bb = fm(z1, z2); // :55
    let mut gamp = aa;
    let mut gampdt = daadt;
    let mut gampdd = daadd;
    let fact_bb = fm(FACT, bb); // :b2
    let qq = fm(zs13inv, fact_bb); // :f0
    let mut gamef = fm(gamp, qq); // :f5
    let mut gamefdt = fm(gampdt, qq); // :11b
    let mut gamefdd = fm(qq, gampdd); // :124
    let tau12 = fm(taufac, aznut); // :77
    let tau12dt = fm(aznut, taufacdt); // :8c
    let qq_tau = fd(1.0, tau12); // :d9
    let mut alf12 = fm(gamef, qq_tau); // :fe
    let mut alf12dt = fm(fs(gamefdt, fm(tau12dt, alf12)), qq_tau); // :120, :12f, :13a
    let mut alf12dd = fm(qq_tau, gamefdd); // :13e

    if alf12 > 1.6 {
        alf12 = 1.6;
        alf12dt = 0.0;
        alf12dd = 0.0;
        gamef = fm(tau12, 1.6); // :752
        gamefdt = fm(tau12dt, 1.6); // :75f
        gamefdd = 0.0;
        let qq_inv = fd(zs13, fact_bb); // :756
        gamp = fm(gamef, qq_inv); // :76d
        gampdt = fm(qq_inv, gamefdt); // :772
        gampdd = 0.0;
    }

    let h12w = fm(qlam0z, bb); // :143
    let dh12wdt = fm(qlam0zdt, bb); // :14f
    let dh12wdd = fm(qlam0zdd, bb); // :154
    let (mut h12, mut dh12dt, mut dh12dd) = (h12w, dh12wdt, dh12wdd);

    if gamef > 0.3 {
        let gamp14 = spyres_math::pow(gamp, 0.25); // :1c6
        let rr_g = fd(1.0, gamp); // :202
        let qq_g = fm(fm(0.25, gamp14), rr_g); // :211, :23b
        let gamp14dt = fm(gampdt, qq_g); // :247
        let gamp14dd = fm(gampdd, qq_g); // :24b
        let rr_g_c = fm(rr_g, 0.5551); // :2fd

        let cc = fs(
            fs(
                fs(
                    fm(fm(gamp, 0.896434), zhat),
                    fm(fm(gamp14, 3.44740), zhat2),
                ), // :221, :25f, :22f, :237, :269
                fm(fa(spyres_math::log(gamp), lzav), 0.5551), // :2cc, :2f4, :358
            ),
            2.996,
        ); // :35d
        let dccdt = fs(
            fs(
                fm(fm(0.896434, gampdt), zhat),
                fm(zhat2, fm(3.44740, gamp14dt)),
            ), // :3c2, :3d1, :397, :3c7, :3e2
            fm(gampdt, rr_g_c),
        ); // :3d8, :3ef
        let dccdd = fs(
            fs(
                fm(fm(0.896434, gampdd), zhat),
                fm(fm(3.44740, gamp14dd), zhat2),
            ), // :4c4, :4d6, :4a2, :4a9, :4e3
            fm(rr_g_c, gampdd),
        ); // :3dd, :4e8

        let a3 = fm(fm(alf12, alf12), alf12); // :2ea, :315
        let da3 = fm(fm(3.0, alf12), alf12); // :2e1, :30b

        let qq_s = fa(fm(0.0128, alf12), 0.014); // :2c2, :2d8
        let dqqdt = fm(0.0128, alf12dt); // :443
        let dqqdd = fm(0.0128, alf12dd); // :535

        // `drrdt = -sum_dt`, `drrdd = -sum_dd`; the object folds the
        // negation into the later sums as subtractions.
        let rr_s = fs(5.0 / 32.0, fm(alf12, qq_s)); // :2ef, :31a
        let sum_dt = fa(fm(dqqdt, alf12), fm(alf12dt, qq_s)); // :46a, :460, :46f
        let sum_dd = fa(fm(qq_s, alf12dd), fm(alf12, dqqdd)); // :48f, :53f, :550

        let ss = fm(rr_s, tau12); // :336
        let dssdt = fs(fm(rr_s, tau12dt), fm(sum_dt, tau12)); // :3b3, :486, :494

        let tt = fs(fm(0.0048, alf12), 0.0098); // :326, :32a
        let dttdt = fm(0.0048, alf12dt); // :42e
        let dttdd = fm(0.0048, alf12dd); // :518

        let uu = fa(fm(alf12, tt), 0.0055); // :33b, :340
        let duudt = fa(fm(dttdt, alf12), fm(alf12dt, tt)); // :43a, :408, :43e
        let duudd = fa(fm(tt, alf12dd), fm(dttdd, alf12)); // :48b, :522, :527

        let alf_gam = fm(alf12, gamef); // :2e5
        let vv = fm(alf_gam, uu); // :349
        let dvvdt = fa(
            fm(duudt, alf_gam),
            fa(fm(fm(gamefdt, alf12), uu), fm(fm(alf12dt, gamef), uu)),
        ); // :3ff, :41f, :417, :424, :429, :451, :456
        let dvvdd = fa(
            fa(fm(fm(alf12dd, gamef), uu), fm(fm(gamefdd, alf12), uu)),
            fm(duudd, alf_gam),
        ); // :4fd, :50a, :4f4, :505, :51d, :53a, :544

        let ss_vv = fa(ss, vv); // :34e
        h12 = fs(cc, fm(ss_vv, a3)); // :36a, :374
        let rr_h = fm(ss_vv, da3); // :36f
        dh12dt = fs(fs(dccdt, fm(rr_h, alf12dt)), fm(fa(dvvdt, dssdt), a3)); // :3e7, :3f4, :4b0, :4ba, :4bf
                                                                             // `dssdd + dvvdd` with `dssdd = -(sum_dd * tau12)` folded.
        dh12dd = fs(
            fs(dccdd, fm(rr_h, alf12dd)),
            fm(fs(dvvdd, fm(sum_dd, tau12)), a3),
        ); // :482, :4f9, :555, :55a, :55f, :564

        let rr_lg = fs(1.0, fm(a3, 0.0562)); // :576, :57b
        let (xlgfac, xl_dt, xl_dd) = if rr_lg >= 0.77 {
            let ss_lg = -fm(da3, 0.0562); // :7e6, :7f2
            let rr_xl = fd(1.0, rr_lg); // :7fa
            (
                rr_lg,
                fm(fm(alf12dt, ss_lg), rr_xl), // :7fe, :806
                fm(fm(alf12dd, ss_lg), rr_xl), // :802, :80a
            )
        } else {
            // `(1/0.77) * 0.0` is `+0.0`.
            (0.77, 0.0, 0.0)
        };

        h12 = fa(h12, spyres_math::log(xlgfac)); // :5ee
        dh12dt = fa(dh12dt, xl_dt); // :5f8
        dh12dd = fa(dh12dd, xl_dd); // :5e8

        if gamef <= 0.8 {
            // `dgamma = 1/(0.8 - 0.3) = 2.0` exactly, and the object
            // evaluates `2*x` as `x + x`.
            let rr_wt = {
                let d = fs(0.8, gamef); // :604
                fa(d, d) // :632
            };
            let ss_wt = {
                let e = fs(gamef, 0.3); // :61a
                fa(e, e) // :63a
            };
            let dss_wt_dt = fa(gamefdt, gamefdt); // :62d
            let dss_wt_dd = fa(gamefdd, gamefdd); // :636
            let vv_s = h12;
            h12 = fa(fm(rr_wt, h12w), fm(vv_s, ss_wt)); // :65a, :668, :696
            dh12dt = fa(
                fm(dss_wt_dt, vv_s),
                fa(
                    fm(dh12dt, ss_wt),
                    fs(fm(dh12wdt, rr_wt), fm(dss_wt_dt, h12w)),
                ),
            ); // :655, :651, :64d, :643, :663, :675, :679
            dh12dd = fa(
                fm(dss_wt_dd, vv_s),
                fa(
                    fm(ss_wt, dh12dd),
                    fs(fm(dh12wdd, rr_wt), fm(h12w, dss_wt_dd)),
                ),
            ); // :671, :66d, :684, :65f, :68d, :69b, :69f
        }
    }

    // `screen5.f90:377` (`screen5.o:0x6a9` `minsd 300.0,%xmm1`, `0x6bd` `maxsd 0.0,%xmm1`, `#1148`, `#1244`).
    h12 = f_max_mesa(f_min_mesa(h12, 300.0), 0.0);
    let scor = spyres_math::exp(h12);
    let (dscor_dt, dscor_dd) = if h12 == 300.0 {
        (0.0, 0.0)
    } else {
        (fm(dh12dt, scor), fm(scor, dh12dd)) // :6fc, :700
    };
    ScreenEval {
        scor,
        dscor_dt,
        dscor_dd,
    }
}

#[cfg(test)]
mod tests {
    use super::screen_extended;

    /// `temp = +Inf` makes `tempi = 0`, `pp = 0` and `0.5/pp = +Inf`, so
    /// `dppdt` (`screen.o:0x277`, `Inf * -0`) and `dppdd` (`:0x27c`,
    /// `Inf * 0`) are created `NaN`s that reach both derivatives through the
    /// weak-screening branch: the x86 default `NaN` on every host (#1606).
    #[test]
    fn screen_extended_infinite_temperature_gives_x86_default_nan_derivatives()
    {
        let sc = screen_extended(
            f64::INFINITY,
            1.0e5,
            8.0,
            16.0,
            64.0,
            16.0,
            8.0,
            16.0,
            8.0,
        );
        assert_eq!(sc.scor.to_bits(), 1.0_f64.to_bits());
        assert_eq!(sc.dscor_dt.to_bits(), 0xFFF8_0000_0000_0000);
        assert_eq!(sc.dscor_dd.to_bits(), 0xFFF8_0000_0000_0000);
    }
}
