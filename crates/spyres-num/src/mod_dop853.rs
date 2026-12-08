//! Hairer's DOP853 integrator as in `num/private/mod_dop853.f`: `do_dop853`
//! (the argument checks and work-array layout), `dp86co` (the integration
//! loop with dense output and the stiffness test) and `hinit` (the initial
//! step). `contd8` is in [`crate::dense_output`].
//!
//! `work` and `iwork` keep the Fortran layout (`work(1:7)` and
//! `iwork(1:20)` are parameters and statistics, then `k1..k10`, `y1` and
//! the dense-output store from `work(21)`; `icomp` from `iwork(21)`).
//! Fortran subscripts are 1-based in the comments and 0-based in the code.
//!
//! Messages upstream writes to unit `lout` are not reproduced (terminal
//! output); the branches that depend on `lout` are.

use crate::dense_output::contd8;
use spyres_autodiff::{f_max_mesa, f_min_mesa};

// Operand order of every Fortran `min`/`max` follows the reference object
// (`minsd`/`maxsd dst, src`; a NaN or a tie gives `src`), checked in
// `mod_dop853.o` of the MESA 26.4.1 build. `dp86co`: `max(|y|,|k5|)` at
// 0x3104 and 0x35e3 (dst `|k5|`), `min(fac11/safe, facc1)` at 0x32ff,
// `max(1e-4, err)` at 0x3756, `fac` at 0x45c7 and 0x45cd, `min(|hnew|,|h|)`
// at 0x463d. `hinit`: 0x338, 0x910, 0x92a, 0x942 and 0x94f.
use crate::NumError;
use spyres_math::pow;

/// `fcn` of `num_fcn.dek`: `(n, x, h, y, f) -> ierr`; the `rpar`/`ipar`
/// arrays belong to the closure. A nonzero `ierr` asks for a smaller step.
pub type Fcn<'a> = dyn FnMut(usize, f64, f64, &[f64], &mut [f64]) -> i32 + 'a;

/// `interp_y` of `num_interp_y.dek`: `(i, s, rwork, iwork) -> (value, ierr)`.
pub type InterpY<'a> = &'a dyn Fn(i32, f64, &[f64], &[i32]) -> (f64, i32);

/// `solout` of `num_solout.dek`: `(nr, xold, x, n, y, rwork, iwork, interp,
/// irtrn)`; `irtrn` is `intent(out)` upstream: a solout that leaves it
/// alone keeps the value the solver set; negative makes the solver return.
pub type Solout<'a> = dyn FnMut(
        i32,
        f64,
        f64,
        usize,
        &mut [f64],
        &mut [f64],
        &mut [i32],
        InterpY<'_>,
        &mut i32,
    ) + 'a;

/// Fortran `sign(a, b)` under `-fno-sign-zero` (the MESA build flag), as the
/// reference objects compile it (`mod_dopri5.o` `hinit` at `0x6c9..0x6df`
/// and `0x9e0..0x9f8`, `mod_dop853.o` `hinit` at `0x345..0x355` and
/// `0x990`): `|a|` when `b == 0` (either zero), otherwise `|a|` with the
/// sign bit of `b`, including a `NaN` `b`.
#[inline]
#[must_use]
pub(crate) fn fsign(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        a.abs().copysign(b)
    }
}

#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
mod coef {
    pub(super) const C2: f64 = 0.526001519587677318785587544488e-01;
    pub(super) const C3: f64 = 0.789002279381515978178381316732e-01;
    pub(super) const C4: f64 = 0.118350341907227396726757197510e+00;
    pub(super) const C5: f64 = 0.281649658092772603273242802490e+00;
    pub(super) const C6: f64 = 0.333333333333333333333333333333e+00;
    pub(super) const C7: f64 = 0.25e+00;
    pub(super) const C8: f64 = 0.307692307692307692307692307692e+00;
    pub(super) const C9: f64 = 0.651282051282051282051282051282e+00;
    pub(super) const C10: f64 = 0.6e+00;
    pub(super) const C11: f64 = 0.857142857142857142857142857142e+00;
    pub(super) const C14: f64 = 0.1e+00;
    pub(super) const C15: f64 = 0.2e+00;
    pub(super) const C16: f64 = 0.777777777777777777777777777778e+00;
    pub(super) const B1: f64 = 5.42937341165687622380535766363e-2;
    pub(super) const B6: f64 = 4.45031289275240888144113950566e0;
    pub(super) const B7: f64 = 1.89151789931450038304281599044e0;
    pub(super) const B8: f64 = -5.8012039600105847814672114227e0;
    pub(super) const B9: f64 = 3.1116436695781989440891606237e-1;
    pub(super) const B10: f64 = -1.52160949662516078556178806805e-1;
    pub(super) const B11: f64 = 2.01365400804030348374776537501e-1;
    pub(super) const B12: f64 = 4.47106157277725905176885569043e-2;
    pub(super) const BHH1: f64 = 0.244094488188976377952755905512e+00;
    pub(super) const BHH2: f64 = 0.733846688281611857341361741547e+00;
    pub(super) const BHH3: f64 = 0.220588235294117647058823529412e-01;
    pub(super) const ER1: f64 = 0.1312004499419488073250102996e-01;
    pub(super) const ER6: f64 = -0.1225156446376204440720569753e+01;
    pub(super) const ER7: f64 = -0.4957589496572501915214079952e+00;
    pub(super) const ER8: f64 = 0.1664377182454986536961530415e+01;
    pub(super) const ER9: f64 = -0.3503288487499736816886487290e+00;
    pub(super) const ER10: f64 = 0.3341791187130174790297318841e+00;
    pub(super) const ER11: f64 = 0.8192320648511571246570742613e-01;
    pub(super) const ER12: f64 = -0.2235530786388629525884427845e-01;
    pub(super) const A21: f64 = 5.26001519587677318785587544488e-2;
    pub(super) const A31: f64 = 1.97250569845378994544595329183e-2;
    pub(super) const A32: f64 = 5.91751709536136983633785987549e-2;
    pub(super) const A41: f64 = 2.95875854768068491816892993775e-2;
    pub(super) const A43: f64 = 8.87627564304205475450678981324e-2;
    pub(super) const A51: f64 = 2.41365134159266685502369798665e-1;
    pub(super) const A53: f64 = -8.84549479328286085344864962717e-1;
    pub(super) const A54: f64 = 9.24834003261792003115737966543e-1;
    pub(super) const A61: f64 = 3.7037037037037037037037037037e-2;
    pub(super) const A64: f64 = 1.70828608729473871279604482173e-1;
    pub(super) const A65: f64 = 1.25467687566822425016691814123e-1;
    pub(super) const A71: f64 = 3.7109375e-2;
    pub(super) const A74: f64 = 1.70252211019544039314978060272e-1;
    pub(super) const A75: f64 = 6.02165389804559606850219397283e-2;
    pub(super) const A76: f64 = -1.7578125e-2;
    pub(super) const A81: f64 = 3.70920001185047927108779319836e-2;
    pub(super) const A84: f64 = 1.70383925712239993810214054705e-1;
    pub(super) const A85: f64 = 1.07262030446373284651809199168e-1;
    pub(super) const A86: f64 = -1.53194377486244017527936158236e-2;
    pub(super) const A87: f64 = 8.27378916381402288758473766002e-3;
    pub(super) const A91: f64 = 6.24110958716075717114429577812e-1;
    pub(super) const A94: f64 = -3.36089262944694129406857109825e0;
    pub(super) const A95: f64 = -8.68219346841726006818189891453e-1;
    pub(super) const A96: f64 = 2.75920996994467083049415600797e1;
    pub(super) const A97: f64 = 2.01540675504778934086186788979e1;
    pub(super) const A98: f64 = -4.34898841810699588477366255144e1;
    pub(super) const A101: f64 = 4.77662536438264365890433908527e-1;
    pub(super) const A104: f64 = -2.48811461997166764192642586468e0;
    pub(super) const A105: f64 = -5.90290826836842996371446475743e-1;
    pub(super) const A106: f64 = 2.12300514481811942347288949897e1;
    pub(super) const A107: f64 = 1.52792336328824235832596922938e1;
    pub(super) const A108: f64 = -3.32882109689848629194453265587e1;
    pub(super) const A109: f64 = -2.03312017085086261358222928593e-2;
    pub(super) const A111: f64 = -9.3714243008598732571704021658e-1;
    pub(super) const A114: f64 = 5.18637242884406370830023853209e0;
    pub(super) const A115: f64 = 1.09143734899672957818500254654e0;
    pub(super) const A116: f64 = -8.14978701074692612513997267357e0;
    pub(super) const A117: f64 = -1.85200656599969598641566180701e1;
    pub(super) const A118: f64 = 2.27394870993505042818970056734e1;
    pub(super) const A119: f64 = 2.49360555267965238987089396762e0;
    pub(super) const A1110: f64 = -3.0467644718982195003823669022e0;
    pub(super) const A121: f64 = 2.27331014751653820792359768449e0;
    pub(super) const A124: f64 = -1.05344954667372501984066689879e1;
    pub(super) const A125: f64 = -2.00087205822486249909675718444e0;
    pub(super) const A126: f64 = -1.79589318631187989172765950534e1;
    pub(super) const A127: f64 = 2.79488845294199600508499808837e1;
    pub(super) const A128: f64 = -2.85899827713502369474065508674e0;
    pub(super) const A129: f64 = -8.87285693353062954433549289258e0;
    pub(super) const A1210: f64 = 1.23605671757943030647266201528e1;
    pub(super) const A1211: f64 = 6.43392746015763530355970484046e-1;
    pub(super) const A141: f64 = 5.61675022830479523392909219681e-2;
    pub(super) const A147: f64 = 2.53500210216624811088794765333e-1;
    pub(super) const A148: f64 = -2.46239037470802489917441475441e-1;
    pub(super) const A149: f64 = -1.24191423263816360469010140626e-1;
    pub(super) const A1410: f64 = 1.5329179827876569731206322685e-1;
    pub(super) const A1411: f64 = 8.20105229563468988491666602057e-3;
    pub(super) const A1412: f64 = 7.56789766054569976138603589584e-3;
    pub(super) const A1413: f64 = -8.298e-3;
    pub(super) const A151: f64 = 3.18346481635021405060768473261e-2;
    pub(super) const A156: f64 = 2.83009096723667755288322961402e-2;
    pub(super) const A157: f64 = 5.35419883074385676223797384372e-2;
    pub(super) const A158: f64 = -5.49237485713909884646569340306e-2;
    pub(super) const A1511: f64 = -1.08347328697249322858509316994e-4;
    pub(super) const A1512: f64 = 3.82571090835658412954920192323e-4;
    pub(super) const A1513: f64 = -3.40465008687404560802977114492e-4;
    pub(super) const A1514: f64 = 1.41312443674632500278074618366e-1;
    pub(super) const A161: f64 = -4.28896301583791923408573538692e-1;
    pub(super) const A166: f64 = -4.69762141536116384314449447206e0;
    pub(super) const A167: f64 = 7.68342119606259904184240953878e0;
    pub(super) const A168: f64 = 4.06898981839711007970213554331e0;
    pub(super) const A169: f64 = 3.56727187455281109270669543021e-1;
    pub(super) const A1613: f64 = -1.39902416515901462129418009734e-3;
    pub(super) const A1614: f64 = 2.9475147891527723389556272149e0;
    pub(super) const A1615: f64 = -9.15095847217987001081870187138e0;
    pub(super) const D41: f64 = -0.84289382761090128651353491142e+01;
    pub(super) const D46: f64 = 0.56671495351937776962531783590e+00;
    pub(super) const D47: f64 = -0.30689499459498916912797304727e+01;
    pub(super) const D48: f64 = 0.23846676565120698287728149680e+01;
    pub(super) const D49: f64 = 0.21170345824450282767155149946e+01;
    pub(super) const D410: f64 = -0.87139158377797299206789907490e+00;
    pub(super) const D411: f64 = 0.22404374302607882758541771650e+01;
    pub(super) const D412: f64 = 0.63157877876946881815570249290e+00;
    pub(super) const D413: f64 = -0.88990336451333310820698117400e-01;
    pub(super) const D414: f64 = 0.18148505520854727256656404962e+02;
    pub(super) const D415: f64 = -0.91946323924783554000451984436e+01;
    pub(super) const D416: f64 = -0.44360363875948939664310572000e+01;
    pub(super) const D51: f64 = 0.10427508642579134603413151009e+02;
    pub(super) const D56: f64 = 0.24228349177525818288430175319e+03;
    pub(super) const D57: f64 = 0.16520045171727028198505394887e+03;
    pub(super) const D58: f64 = -0.37454675472269020279518312152e+03;
    pub(super) const D59: f64 = -0.22113666853125306036270938578e+02;
    pub(super) const D510: f64 = 0.77334326684722638389603898808e+01;
    pub(super) const D511: f64 = -0.30674084731089398182061213626e+02;
    pub(super) const D512: f64 = -0.93321305264302278729567221706e+01;
    pub(super) const D513: f64 = 0.15697238121770843886131091075e+02;
    pub(super) const D514: f64 = -0.31139403219565177677282850411e+02;
    pub(super) const D515: f64 = -0.93529243588444783865713862664e+01;
    pub(super) const D516: f64 = 0.35816841486394083752465898540e+02;
    pub(super) const D61: f64 = 0.19985053242002433820987653617e+02;
    pub(super) const D66: f64 = -0.38703730874935176555105901742e+03;
    pub(super) const D67: f64 = -0.18917813819516756882830838328e+03;
    pub(super) const D68: f64 = 0.52780815920542364900561016686e+03;
    pub(super) const D69: f64 = -0.11573902539959630126141871134e+02;
    pub(super) const D610: f64 = 0.68812326946963000169666922661e+01;
    pub(super) const D611: f64 = -0.10006050966910838403183860980e+01;
    pub(super) const D612: f64 = 0.77771377980534432092869265740e+00;
    pub(super) const D613: f64 = -0.27782057523535084065932004339e+01;
    pub(super) const D614: f64 = -0.60196695231264120758267380846e+02;
    pub(super) const D615: f64 = 0.84320405506677161018159903784e+02;
    pub(super) const D616: f64 = 0.11992291136182789328035130030e+02;
    pub(super) const D71: f64 = -0.25693933462703749003312586129e+02;
    pub(super) const D76: f64 = -0.15418974869023643374053993627e+03;
    pub(super) const D77: f64 = -0.23152937917604549567536039109e+03;
    pub(super) const D78: f64 = 0.35763911791061412378285349910e+03;
    pub(super) const D79: f64 = 0.93405324183624310003907691704e+02;
    pub(super) const D710: f64 = -0.37458323136451633156875139351e+02;
    pub(super) const D711: f64 = 0.10409964950896230045147246184e+03;
    pub(super) const D712: f64 = 0.29840293426660503123344363579e+02;
    pub(super) const D713: f64 = -0.43533456590011143754432175058e+02;
    pub(super) const D714: f64 = 0.96324553959188282948394950600e+02;
    pub(super) const D715: f64 = -0.39177261675615439165231486172e+02;
    pub(super) const D716: f64 = -0.14972683625798562581422125276e+03;
}
#[allow(clippy::wildcard_imports)]
use coef::*;

/// Scalar controls `do_dop853` hands to `dp86co`.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct Dp86Params {
    /// Maximum step count (`nmax`).
    pub nmax: i32,
    /// Rounding unit (`uround`).
    pub uround: f64,
    /// Stiffness check cadence (`nstiff`).
    pub nstiff: i32,
    /// Safety factor (`safe`).
    pub safe: f64,
    /// Step-size stabilization parameter (`beta`).
    pub beta: f64,
    /// Step-size shrink factor bound (`fac1`).
    pub fac1: f64,
    /// Step-size growth factor bound (`fac2`).
    pub fac2: f64,
}

/// `do_dop853` (`mod_dop853.f:25-214`). Integrates `y' = f(x, y)` from `x`
/// to `xend`; `x`, `y` and `h` are updated (the Fortran passes `h` on to
/// `dp86co`, which updates the caller's variable, and `work(7)` receives
/// the final value, as the reference object does). `rtol` and `atol` have
/// length 1 (`itol = 0`) or `n`. Returns `idid`: 1 success, 2 stopped by
/// `solout`, -1 bad input, -2 too many steps, -3 step too small, -4 stiff
/// (with `lout < 0`), -5 `fcn` failed at the start.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `fcn` fails inside `hinit`:
/// upstream returns before setting the step (`mod_dop853.f:765` against
/// `:789`), and the unset value would become `h` (`:427`) and leave through
/// `work(7)` (`:198`) (`#169`).
///
/// # Panics
///
/// Panics if `n` does not fit in `i32`.
#[allow(clippy::too_many_arguments)]
pub fn do_dop853(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    h: &mut f64,
    max_step_size: f64,
    max_steps: i32,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    work: &mut [f64],
    iwork: &mut [i32],
    lout: i32,
) -> Result<i32, NumError> {
    let lwork = work.len();
    let liwork = iwork.len();
    let mut nfcn = 0_i32;
    let mut nstep = 0_i32;
    let mut naccpt = 0_i32;
    let mut nrejct = 0_i32;
    let mut arret = false;
    let nmax;
    if max_steps == 0 {
        nmax = 100_000;
    } else {
        nmax = max_steps;
        if nmax <= 0 {
            arret = true;
        }
    }
    // iwork(2): method.
    if iwork[1] != 0 {
        let meth = iwork[1];
        if meth <= 0 || meth >= 4 {
            arret = true;
        }
    }
    let mut nstiff = iwork[3];
    if nstiff == 0 {
        nstiff = 1000;
    }
    if nstiff < 0 {
        nstiff = nmax + 10;
    }
    let nrdens = iwork[4];
    let nrd = usize::try_from(nrdens).unwrap_or(0);
    if nrdens < 0 || usize::try_from(nrdens).map_or(true, |v| v > n) {
        arret = true;
    } else if nrd == n {
        for i in 1..=nrd {
            iwork[i + 19] = i32::try_from(i).expect("dop853: n fits i32");
        }
    }
    let uround;
    if work[0] == 0.0 {
        uround = 2.3e-16;
    } else {
        uround = work[0];
        if uround <= 1.0e-35 || uround >= 1.0 {
            arret = true;
        }
    }
    let safe;
    if work[1] == 0.0 {
        safe = 0.9;
    } else {
        safe = work[1];
        if safe >= 1.0 || safe <= 1.0e-4 {
            arret = true;
        }
    }
    let fac1 = if work[2] == 0.0 { 0.333 } else { work[2] };
    let fac2 = if work[3] == 0.0 { 6.0 } else { work[3] };
    let beta;
    if work[4] <= 0.0 {
        beta = 0.0;
    } else {
        beta = work[4];
        if beta > 0.2 {
            // `mod_dop853.f:109-113`.
            arret = true;
        }
    }
    let hmax = if max_step_size == 0.0 {
        xend - *x
    } else {
        max_step_size
    };
    // Storage: k1..k10, y1, then the dense-output store.
    let iek1 = 21_usize;
    let ieco = iek1 + 11 * n;
    let istore = ieco + (3 + 8 * nrd) - 1;
    if istore > lwork {
        arret = true;
    }
    let icomp = 21_usize;
    let istore_i = icomp + nrd - 1;
    if istore_i > liwork {
        arret = true;
    }
    if arret {
        return Ok(-1);
    }
    let params = Dp86Params {
        nmax,
        uround,
        nstiff,
        safe,
        beta,
        fac1,
        fac2,
    };
    let idid;
    {
        let (head, rest) = work.split_at_mut(iek1 - 1);
        let _ = head;
        let (k1, rest) = rest.split_at_mut(n);
        let (k2, rest) = rest.split_at_mut(n);
        let (k3, rest) = rest.split_at_mut(n);
        let (k4, rest) = rest.split_at_mut(n);
        let (k5, rest) = rest.split_at_mut(n);
        let (k6, rest) = rest.split_at_mut(n);
        let (k7, rest) = rest.split_at_mut(n);
        let (k8, rest) = rest.split_at_mut(n);
        let (k9, rest) = rest.split_at_mut(n);
        let (k10, rest) = rest.split_at_mut(n);
        let (y1, rwork) = rest.split_at_mut(n);
        let icomp_s: Vec<i32> = iwork[icomp - 1..icomp - 1 + nrd].to_vec();
        idid = dp86co(
            n,
            fcn,
            x,
            y,
            xend,
            hmax,
            h,
            rtol,
            atol,
            itol,
            lout,
            solout,
            iout,
            &params,
            [k1, k2, k3, k4, k5, k6, k7, k8, k9, k10],
            y1,
            rwork,
            &icomp_s,
            nrd,
            (&mut nfcn, &mut nstep, &mut naccpt, &mut nrejct),
        )?;
    }
    work[6] = *h;
    iwork[16] = nfcn;
    iwork[17] = nstep;
    iwork[18] = naccpt;
    iwork[19] = nrejct;
    Ok(idid)
}

/// `dp86co` (`mod_dop853.f:216-710`): the DOP853 integration loop. `k` holds
/// `k1..k10` (`work(iek1..)`), `rwork` the dense-output store (`xold`,
/// `h`, then `8*nrd` coefficients), `icomp` the components kept for dense
/// output, and `stats` `(nfcn, nstep, naccpt, nrejct)`. `meth` (`iwork(2)`)
/// is not used by upstream's loop. Returns `idid`.
///
/// # Errors
///
/// Propagates `hinit` `fcn` evaluation failures (`#169`).
#[doc(hidden)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn dp86co(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    hmax_in: f64,
    h_out: &mut f64,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    lout: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    p: &Dp86Params,
    k: [&mut [f64]; 10],
    y1: &mut [f64],
    rwork: &mut [f64],
    icomp: &[i32],
    nrd: usize,
    stats: (&mut i32, &mut i32, &mut i32, &mut i32),
) -> Result<i32, NumError> {
    let [k1, k2, k3, k4, k5, k6, k7, k8, k9, k10] = k;
    let (nfcn, nstep, naccpt, nrejct) = stats;
    let (uround, safe, beta, fac1, fac2) =
        (p.uround, p.safe, p.beta, p.fac1, p.fac2);
    let mut h = *h_out;
    let mut facold = 1.0e-4_f64;
    let expo1 = 1.0 / 8.0 - beta * 0.2;
    let facc1 = 1.0 / fac1;
    let facc2 = 1.0 / fac2;
    let posneg = fsign(1.0, xend - *x);
    let atoli = atol[0];
    let rtoli = rtol[0];
    let mut last = false;
    let mut hlamb = 0.0_f64;
    let mut iasti = 0_i32;
    let mut nonsti = 0_i32;
    let mut hout = 0.0_f64;
    let mut hnew: f64;
    let idid;
    // `iwork(nrd+1)` is a local array upstream.
    let mut iwork_l = vec![0_i32; nrd + 1];
    let idx = |i: i32| usize::try_from(i).expect("dop853: icomp") - 1;
    let mut ierr = fcn(n, *x, h, y, k1);
    if ierr != 0 {
        *h_out = h;
        return Ok(-5);
    }
    let hmax = hmax_in.abs();
    let iord = 8;
    if h == 0.0 {
        let (hh, e) = hinit(
            n, fcn, *x, y, xend, posneg, k1, k2, k3, iord, hmax, atol, rtol,
            itol,
        );
        if e != 0 {
            // `hinit` returns before setting its result (`mod_dop853.f:765`
            // against `:789`), so the unset value would become `h` (`:427`)
            // and leave through `work(7)` (`:198`): no defined behaviour.
            return Err(NumError::InvalidParameter(
                "dop853: fcn failed in hinit; h is unset upstream (#169)",
            ));
        }
        h = hh;
        ierr = e;
    }
    if ierr != 0 {
        *h_out = h;
        return Ok(-5);
    }
    *nfcn += 2;
    let mut reject = false;
    let mut xold = *x;
    let mut irtrn = 1_i32;
    if iout >= 1 {
        hout = 1.0;
        rwork[0] = xold;
        rwork[1] = hout;
        iwork_l[0] = i32::try_from(nrd).expect("dop853: nrd fits i32");
        iwork_l[1..=nrd].copy_from_slice(&icomp[..nrd]);
        for j in 1..=nrd {
            let i = idx(icomp[j - 1]);
            let cont = &mut rwork[2..];
            cont[j - 1] = y[i];
            for m in 1..=7 {
                cont[j + nrd * m - 1] = 0.0;
            }
        }
        solout(
            *naccpt + 1,
            xold,
            *x,
            n,
            y,
            &mut rwork[..3 + 8 * nrd],
            &mut iwork_l,
            &contd8_interp,
            &mut irtrn,
        );
        if irtrn < 0 {
            *h_out = h;
            return Ok(2);
        }
    }
    // Retry after an `fcn` failure: `hnew = h/facc1; h = hnew; GOTO 1`.
    macro_rules! try_fcn {
        ($e:expr) => {
            if $e != 0 {
                hnew = h / facc1;
                h = hnew;
                continue;
            }
        };
    }
    loop {
        if *nstep > p.nmax {
            // Label 78.
            idid = -2;
            break;
        }
        if 0.1 * h.abs() <= x.abs() * uround {
            // Label 77.
            idid = -3;
            break;
        }
        if (*x + 1.01 * h - xend) * posneg > 0.0 {
            h = xend - *x;
            last = true;
        }
        *nstep += 1;
        if irtrn >= 2 {
            try_fcn!(fcn(n, *x, h, y, k1));
        }
        for i in 0..n {
            y1[i] = y[i] + h * A21 * k1[i];
        }
        try_fcn!(fcn(n, *x + C2 * h, h, y1, k2));
        for i in 0..n {
            y1[i] = y[i] + h * (A31 * k1[i] + A32 * k2[i]);
        }
        try_fcn!(fcn(n, *x + C3 * h, h, y1, k3));
        for i in 0..n {
            y1[i] = y[i] + h * (A41 * k1[i] + A43 * k3[i]);
        }
        try_fcn!(fcn(n, *x + C4 * h, h, y1, k4));
        for i in 0..n {
            y1[i] = y[i] + h * (A51 * k1[i] + A53 * k3[i] + A54 * k4[i]);
        }
        try_fcn!(fcn(n, *x + C5 * h, h, y1, k5));
        for i in 0..n {
            y1[i] = y[i] + h * (A61 * k1[i] + A64 * k4[i] + A65 * k5[i]);
        }
        try_fcn!(fcn(n, *x + C6 * h, h, y1, k6));
        for i in 0..n {
            y1[i] = y[i]
                + h * (A71 * k1[i] + A74 * k4[i] + A75 * k5[i] + A76 * k6[i]);
        }
        try_fcn!(fcn(n, *x + C7 * h, h, y1, k7));
        for i in 0..n {
            y1[i] = y[i]
                + h * (A81 * k1[i]
                    + A84 * k4[i]
                    + A85 * k5[i]
                    + A86 * k6[i]
                    + A87 * k7[i]);
        }
        try_fcn!(fcn(n, *x + C8 * h, h, y1, k8));
        for i in 0..n {
            y1[i] = y[i]
                + h * (A91 * k1[i]
                    + A94 * k4[i]
                    + A95 * k5[i]
                    + A96 * k6[i]
                    + A97 * k7[i]
                    + A98 * k8[i]);
        }
        try_fcn!(fcn(n, *x + C9 * h, h, y1, k9));
        for i in 0..n {
            y1[i] = y[i]
                + h * (A101 * k1[i]
                    + A104 * k4[i]
                    + A105 * k5[i]
                    + A106 * k6[i]
                    + A107 * k7[i]
                    + A108 * k8[i]
                    + A109 * k9[i]);
        }
        try_fcn!(fcn(n, *x + C10 * h, h, y1, k10));
        for i in 0..n {
            y1[i] = y[i]
                + h * (A111 * k1[i]
                    + A114 * k4[i]
                    + A115 * k5[i]
                    + A116 * k6[i]
                    + A117 * k7[i]
                    + A118 * k8[i]
                    + A119 * k9[i]
                    + A1110 * k10[i]);
        }
        try_fcn!(fcn(n, *x + C11 * h, h, y1, k2));
        let xph = *x + h;
        for i in 0..n {
            y1[i] = y[i]
                + h * (A121 * k1[i]
                    + A124 * k4[i]
                    + A125 * k5[i]
                    + A126 * k6[i]
                    + A127 * k7[i]
                    + A128 * k8[i]
                    + A129 * k9[i]
                    + A1210 * k10[i]
                    + A1211 * k2[i]);
        }
        try_fcn!(fcn(n, xph, h, y1, k3));
        *nfcn += 11;
        for i in 0..n {
            k4[i] = B1 * k1[i]
                + B6 * k6[i]
                + B7 * k7[i]
                + B8 * k8[i]
                + B9 * k9[i]
                + B10 * k10[i]
                + B11 * k2[i]
                + B12 * k3[i];
            k5[i] = y[i] + h * k4[i];
        }
        let mut err = 0.0_f64;
        let mut err2 = 0.0_f64;
        for i in 0..n {
            let sk = if itol == 0 {
                atoli + rtoli * f_max_mesa(k5[i].abs(), y[i].abs())
            } else {
                atol[i] + rtol[i] * f_max_mesa(k5[i].abs(), y[i].abs())
            };
            let mut erri = k4[i] - BHH1 * k1[i] - BHH2 * k9[i] - BHH3 * k3[i];
            let t = erri / sk;
            err2 += t * t;
            erri = ER1 * k1[i]
                + ER6 * k6[i]
                + ER7 * k7[i]
                + ER8 * k8[i]
                + ER9 * k9[i]
                + ER10 * k10[i]
                + ER11 * k2[i]
                + ER12 * k3[i];
            let t = erri / sk;
            err += t * t;
        }
        let mut deno = err + 0.01 * err2;
        if deno <= 0.0 {
            deno = 1.0;
        }
        err = h.abs() * err * (1.0 / (n as f64 * deno)).sqrt();
        let fac11 = pow(err, expo1);
        let mut fac = fac11 / pow(facold, beta);
        fac = f_max_mesa(f_min_mesa(fac / safe, facc1), facc2);
        hnew = h / fac;
        if err <= 1.0 {
            facold = f_max_mesa(1.0e-4, err);
            *naccpt += 1;
            try_fcn!(fcn(n, xph, h, k5, k4));
            *nfcn += 1;
            if *naccpt % p.nstiff == 0 || iasti > 0 {
                let mut stnum = 0.0_f64;
                let mut stden = 0.0_f64;
                for i in 0..n {
                    let d = k4[i] - k3[i];
                    stnum += d * d;
                    let d = k5[i] - y1[i];
                    stden += d * d;
                }
                if stden > 0.0 {
                    hlamb = h.abs() * (stnum / stden).sqrt();
                }
                if hlamb > 6.1 {
                    nonsti = 0;
                    iasti += 1;
                    if iasti == 15 && lout < 0 {
                        // Label 76.
                        idid = -4;
                        break;
                    }
                } else {
                    nonsti += 1;
                    if nonsti == 6 {
                        iasti = 0;
                    }
                }
            }
            if iout >= 2 {
                for j in 1..=nrd {
                    let i = idx(icomp[j - 1]);
                    let cont = &mut rwork[2..];
                    cont[j - 1] = y[i];
                    let ydiff = k5[i] - y[i];
                    cont[j + nrd - 1] = ydiff;
                    let bspl = h * k1[i] - ydiff;
                    cont[j + nrd * 2 - 1] = bspl;
                    cont[j + nrd * 3 - 1] = ydiff - h * k4[i] - bspl;
                    cont[j + nrd * 4 - 1] = D41 * k1[i]
                        + D46 * k6[i]
                        + D47 * k7[i]
                        + D48 * k8[i]
                        + D49 * k9[i]
                        + D410 * k10[i]
                        + D411 * k2[i]
                        + D412 * k3[i];
                    cont[j + nrd * 5 - 1] = D51 * k1[i]
                        + D56 * k6[i]
                        + D57 * k7[i]
                        + D58 * k8[i]
                        + D59 * k9[i]
                        + D510 * k10[i]
                        + D511 * k2[i]
                        + D512 * k3[i];
                    cont[j + nrd * 6 - 1] = D61 * k1[i]
                        + D66 * k6[i]
                        + D67 * k7[i]
                        + D68 * k8[i]
                        + D69 * k9[i]
                        + D610 * k10[i]
                        + D611 * k2[i]
                        + D612 * k3[i];
                    cont[j + nrd * 7 - 1] = D71 * k1[i]
                        + D76 * k6[i]
                        + D77 * k7[i]
                        + D78 * k8[i]
                        + D79 * k9[i]
                        + D710 * k10[i]
                        + D711 * k2[i]
                        + D712 * k3[i];
                }
                for i in 0..n {
                    y1[i] = y[i]
                        + h * (A141 * k1[i]
                            + A147 * k7[i]
                            + A148 * k8[i]
                            + A149 * k9[i]
                            + A1410 * k10[i]
                            + A1411 * k2[i]
                            + A1412 * k3[i]
                            + A1413 * k4[i]);
                }
                try_fcn!(fcn(n, *x + C14 * h, h, y1, k10));
                for i in 0..n {
                    y1[i] = y[i]
                        + h * (A151 * k1[i]
                            + A156 * k6[i]
                            + A157 * k7[i]
                            + A158 * k8[i]
                            + A1511 * k2[i]
                            + A1512 * k3[i]
                            + A1513 * k4[i]
                            + A1514 * k10[i]);
                }
                try_fcn!(fcn(n, *x + C15 * h, h, y1, k2));
                for i in 0..n {
                    y1[i] = y[i]
                        + h * (A161 * k1[i]
                            + A166 * k6[i]
                            + A167 * k7[i]
                            + A168 * k8[i]
                            + A169 * k9[i]
                            + A1613 * k4[i]
                            + A1614 * k10[i]
                            + A1615 * k2[i]);
                }
                try_fcn!(fcn(n, *x + C16 * h, h, y1, k3));
                *nfcn += 3;
                for j in 1..=nrd {
                    let i = idx(icomp[j - 1]);
                    let cont = &mut rwork[2..];
                    cont[j + nrd * 4 - 1] = h
                        * (cont[j + nrd * 4 - 1]
                            + D413 * k4[i]
                            + D414 * k10[i]
                            + D415 * k2[i]
                            + D416 * k3[i]);
                    cont[j + nrd * 5 - 1] = h
                        * (cont[j + nrd * 5 - 1]
                            + D513 * k4[i]
                            + D514 * k10[i]
                            + D515 * k2[i]
                            + D516 * k3[i]);
                    cont[j + nrd * 6 - 1] = h
                        * (cont[j + nrd * 6 - 1]
                            + D613 * k4[i]
                            + D614 * k10[i]
                            + D615 * k2[i]
                            + D616 * k3[i]);
                    cont[j + nrd * 7 - 1] = h
                        * (cont[j + nrd * 7 - 1]
                            + D713 * k4[i]
                            + D714 * k10[i]
                            + D715 * k2[i]
                            + D716 * k3[i]);
                }
                hout = h;
            }
            k1[..n].copy_from_slice(&k4[..n]);
            y[..n].copy_from_slice(&k5[..n]);
            xold = *x;
            *x = xph;
            if iout >= 1 {
                rwork[0] = xold;
                rwork[1] = hout;
                iwork_l[0] = i32::try_from(nrd).expect("dop853: nrd fits i32");
                iwork_l[1..=nrd].copy_from_slice(&icomp[..nrd]);
                solout(
                    *naccpt + 1,
                    xold,
                    *x,
                    n,
                    y,
                    &mut rwork[..3 + 8 * nrd],
                    &mut iwork_l,
                    &contd8_interp,
                    &mut irtrn,
                );
                if irtrn < 0 {
                    // Label 79.
                    idid = 2;
                    break;
                }
            }
            if last {
                h = hnew;
                idid = 1;
                break;
            }
            if hnew.abs() > hmax {
                hnew = posneg * hmax;
            }
            if reject {
                hnew = posneg * f_min_mesa(hnew.abs(), h.abs());
            }
            reject = false;
        } else {
            hnew = h / f_min_mesa(fac11 / safe, facc1);
            reject = true;
            if *naccpt >= 1 {
                *nrejct += 1;
            }
            last = false;
        }
        h = hnew;
    }
    *h_out = h;
    Ok(idid)
}

/// `contd8` as the `interp_y` callback handed to `solout`.
fn contd8_interp(i: i32, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    contd8(i, x, rwork, iwork)
}

/// `hinit` (`mod_dop853.f:712-791`): the initial step size. Returns
/// `(h, ierr)`; when `fcn` fails upstream returns with `ierr` set and the
/// function value unset (the `idid = -5` there assigns an implicitly typed
/// local), so the value is meaningless then; the caller turns that into an
/// error (`#169`).
#[allow(clippy::too_many_arguments)]
pub fn hinit(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: f64,
    y: &[f64],
    _xend: f64,
    posneg: f64,
    f0: &[f64],
    f1: &mut [f64],
    y1: &mut [f64],
    iord: i32,
    hmax: f64,
    atol: &[f64],
    rtol: &[f64],
    itol: i32,
) -> (f64, i32) {
    let mut dnf = 0.0_f64;
    let mut dny = 0.0_f64;
    let atoli = atol[0];
    let rtoli = rtol[0];
    for i in 0..n {
        let sk = if itol == 0 {
            atoli + rtoli * y[i].abs()
        } else {
            atol[i] + rtol[i] * y[i].abs()
        };
        let a = f0[i] / sk;
        dnf += a * a;
        let b = y[i] / sk;
        dny += b * b;
    }
    let mut h = if dnf <= 1.0e-10 || dny <= 1.0e-10 {
        1.0e-6
    } else {
        (dny / dnf).sqrt() * 0.01
    };
    h = f_min_mesa(h, hmax);
    h = fsign(h, posneg);
    for i in 0..n {
        y1[i] = y[i] + h * f0[i];
    }
    let ierr = fcn(n, x + h, h, y1, f1);
    if ierr != 0 {
        return (0.0, ierr);
    }
    let mut der2 = 0.0_f64;
    for i in 0..n {
        let sk = if itol == 0 {
            atoli + rtoli * y[i].abs()
        } else {
            atol[i] + rtol[i] * y[i].abs()
        };
        let a = (f1[i] - f0[i]) / sk;
        der2 += a * a;
    }
    der2 = der2.sqrt() / h;
    let der12 = f_max_mesa(der2.abs(), dnf.sqrt());
    let h1 = if der12 <= 1.0e-15 {
        f_max_mesa(h.abs() * 1.0e-3, 1.0e-6)
    } else {
        pow(0.01 / der12, 1.0 / f64::from(iord))
    };
    h = f_min_mesa(f_min_mesa(100.0 * h.abs(), hmax), h1);
    (fsign(h, posneg), 0)
}

/// `dop853` of `num_dop853.dek:21-55`: the public entry point, which calls
/// [`do_dop853`] unchanged.
///
/// # Errors
///
/// As [`do_dop853`].
///
/// # Panics
///
/// Panics if `n` does not fit in `i32`.
#[allow(clippy::too_many_arguments)]
pub fn dop853(
    n: usize,
    fcn: &mut Fcn<'_>,
    x: &mut f64,
    y: &mut [f64],
    xend: f64,
    h: &mut f64,
    max_step_size: f64,
    max_steps: i32,
    rtol: &[f64],
    atol: &[f64],
    itol: i32,
    solout: &mut Solout<'_>,
    iout: i32,
    work: &mut [f64],
    iwork: &mut [i32],
    lout: i32,
) -> Result<i32, NumError> {
    do_dop853(
        n,
        fcn,
        x,
        y,
        xend,
        h,
        max_step_size,
        max_steps,
        rtol,
        atol,
        itol,
        solout,
        iout,
        work,
        iwork,
        lout,
    )
}
