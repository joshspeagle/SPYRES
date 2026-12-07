//! Continuous-output routines and the Dormand-Prince coefficients of the
//! explicit Runge-Kutta and Rosenbrock integrators: `contd8`
//! (`num/private/mod_dop853.f`), `cdopri` (`mod_dopri5.f`) and `contro3`,
//! `contro4` (`mod_rosenbrock.f`).
//!
//! The integrators hand `rwork`/`iwork` to the solution callback, and these
//! functions read the dense-output coefficients back from them. The
//! Fortran subscripts are 1-based, so the code below keeps them 1-based
//! through small local accessors.

/// `contd8` (`mod_dop853.f:793-834`): the dense-output approximation to
/// the `ii`-th component of the solution at `x`, from the interpolation
/// data DOP853 leaves in `rwork` (`xold`, `h`, then `8*nd` coefficients) and
/// `iwork` (`nd`, then `icomp(1:nd)`). Returns `(value, ierr)`; `ierr = -1`
/// and a value of 0 when `ii` is not in `icomp`.
///
/// Reproduced as upstream (deferred bug, issue number to be added):
/// `conpar` (`mod_dop853.f:831`) has no declaration and `mod_dop853.f` has
/// no `implicit` statement in `contd8`, so it is a default-kind (binary32)
/// real. The reference object rounds it to single precision on the store
/// (`cvtsd2ss`/`cvtss2sd` at offset `0xc3` of `__mod_dop853_MOD_contd8` in
/// `mod_dop853.o` of the 26.4.1 build), which this function does with
/// `as f32 as f64`.
///
/// # Panics
///
/// Panics if `iwork[0]` is negative or the slices are shorter than the
/// Fortran arrays (upstream would read past their end).
#[must_use]
pub fn contd8(ii: i32, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    let nd = usize::try_from(iwork[0]).expect("contd8: negative nd");
    let xold = rwork[0];
    let h = rwork[1];
    // `icomp => iwork(2:nd+1)`, `con => rwork(3:3+8*nd)`.
    let icomp = |j: usize| iwork[j];
    let con = |k: usize| rwork[1 + k];
    let mut i = 0_usize;
    for j in 1..=nd {
        if icomp(j) == ii {
            i = j;
            break;
        }
    }
    if i == 0 {
        return (0.0, -1);
    }
    let s = (x - xold) / h;
    let s1 = 1.0 - s;
    let conpar = f64::from(
        (con(i + nd * 4)
            + s * (con(i + nd * 5)
                + s1 * (con(i + nd * 6) + s * con(i + nd * 7)))) as f32,
    );
    let value = con(i)
        + s * (con(i + nd)
            + s1 * (con(i + nd * 2) + s * (con(i + nd * 3) + s1 * conpar)));
    (value, 0)
}

/// `contro3` (`mod_rosenbrock.f:1790-1811`): quadratic dense output of the
/// third-order Rosenbrock methods for component `i` (1-based) at `x`.
/// `iwork` holds `lrc` and `n`; `rwork` holds `cont(1:lrc)`, `xold`, `h`.
/// Returns `(value, ierr)` with `ierr = 0`.
///
/// # Panics
///
/// Panics if `iwork` holds negative sizes or the slices are shorter than
/// the Fortran arrays (upstream would read past their end).
#[must_use]
pub fn contro3(i: usize, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    let lrc = usize::try_from(iwork[0]).expect("contro3: negative lrc");
    let n = usize::try_from(iwork[1]).expect("contro3: negative n");
    let cont = |k: usize| rwork[k - 1];
    let xold = rwork[lrc];
    let h = rwork[lrc + 1];
    let dx = x - xold;
    let s = dx / h;
    let s2 = s * s;
    let value = (1.0 - s2) * cont(i)
        + dx * (1.0 - s) * cont(i + 2 * n)
        + s2 * cont(i + n);
    (value, 0)
}

/// `contro4` (`mod_rosenbrock.f:1814-1834`): cubic dense output of the
/// fourth-order Rosenbrock methods for component `i` (1-based) at `x`,
/// with the same `rwork`/`iwork` layout as [`contro3`]. Returns
/// `(value, ierr)` with `ierr = 0`.
///
/// # Panics
///
/// Panics if `iwork` holds negative sizes or the slices are shorter than
/// the Fortran arrays (upstream would read past their end).
#[must_use]
pub fn contro4(i: usize, x: f64, rwork: &[f64], iwork: &[i32]) -> (f64, i32) {
    let lrc = usize::try_from(iwork[0]).expect("contro4: negative lrc");
    let n = usize::try_from(iwork[1]).expect("contro4: negative n");
    let cont = |k: usize| rwork[k - 1];
    let xold = rwork[lrc];
    let h = rwork[lrc + 1];
    let s = (x - xold) / h;
    let value = cont(i) * (1.0 - s)
        + s * (cont(i + n)
            + (1.0 - s) * (cont(i + n * 2) + s * cont(i + n * 3)));
    (value, 0)
}

/// The Runge-Kutta coefficients `cdopri` of `mod_dopri5.f` sets (Dormand
/// and Prince 1980) and the dense-output coefficients of Shampine (1986).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cdopri {
    /// Nodes `c2` to `c5`.
    pub c: [f64; 4],
    /// Error coefficients `e1`, `e3`, `e4`, `e5`, `e6`, `e7`.
    pub e: [f64; 6],
    /// `a21`.
    pub a21: f64,
    /// `a31`, `a32`.
    pub a3: [f64; 2],
    /// `a41`, `a42`, `a43`.
    pub a4: [f64; 3],
    /// `a51` to `a54`.
    pub a5: [f64; 4],
    /// `a61` to `a65`.
    pub a6: [f64; 5],
    /// `a71`, `a73`, `a74`, `a75`, `a76`.
    pub a7: [f64; 5],
    /// Dense-output coefficients `d1`, `d3`, `d4`, `d5`, `d6`, `d7`.
    pub d: [f64; 6],
}

/// `cdopri` (`mod_dopri5.f:589-643`): the coefficients, in the argument
/// order of the Fortran routine. The locals `a72` and `e2` are declared but
/// never set upstream and are not part of the argument list.
#[must_use]
pub fn cdopri() -> Cdopri {
    Cdopri {
        c: [0.2, 0.3, 0.8, 8.0 / 9.0],
        e: [
            71.0 / 57600.0,
            -71.0 / 16695.0,
            71.0 / 1920.0,
            -17253.0 / 339_200.0,
            22.0 / 525.0,
            -1.0 / 40.0,
        ],
        a21: 0.2,
        a3: [3.0 / 40.0, 9.0 / 40.0],
        a4: [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        a5: [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
        ],
        a6: [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
        a7: [
            35.0 / 384.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
        d: [
            -12_715_105_075.0 / 11_282_082_432.0,
            87_487_479_700.0 / 32_700_410_799.0,
            -10_690_763_975.0 / 1_880_347_072.0,
            701_980_252_875.0 / 199_316_789_632.0,
            -1_453_857_185.0 / 822_651_844.0,
            69_997_945.0 / 29_380_423.0,
        ],
    }
}
