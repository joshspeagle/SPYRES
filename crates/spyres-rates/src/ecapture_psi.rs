// SPDX-License-Identifier: GPL-3.0-or-later
//! On-the-fly Fermi-Dirac phase-space integrals for special electron-capture
//! and $\beta^-$ weak rates (`rates/private/eval_psi.f90`).

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_eos::gauss_fermi::dfermi;

use crate::types::RatesError;

/// `fd_integral` (`rates/private/eval_psi.f90:31-44`): the complete
/// Fermi-Dirac integral of order `dk` at `y` with `theta = 0`
/// (`eos_fermi_dirac_integral`), carried as an `auto_diff` value whose
/// derivatives are `dF_dy * dy`.
#[inline]
#[must_use]
pub fn fd_integral(
    dk: f64,
    y: AutoDiffReal2VarOrder1,
) -> AutoDiffReal2VarOrder1 {
    let (fval, df_dy, _df_dz) = dfermi(dk, y.val, 0.0);
    AutoDiffReal2VarOrder1::new(fval, [df_dy * y.d1[0], df_dy * y.d1[1]])
}

/// `do_psi_Iec_and_Jec` (`rates/private/eval_psi.f90:47-91`): phase-space
/// integrals for electron capture.
///
/// # Errors
/// Returns [`RatesError::InvalidOption`] when `zeta > -beta`, where upstream
/// executes `stop "ECAPTURE:  zeta > -beta"` (`eval_psi.f90:68`, issue `#884`).
pub fn psi_iec_and_jec(
    beta: AutoDiffReal2VarOrder1,
    zeta: AutoDiffReal2VarOrder1,
    eta: AutoDiffReal2VarOrder1,
) -> Result<(AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1), RatesError> {
    // `eval_psi.f90:68`: upstream stops the program here (#884).
    if zeta > -beta {
        return Err(RatesError::InvalidOption(format!(
            "ECAPTURE:  zeta > -beta (zeta = {:e}, beta = {:e}); MESA 26.4.1 \
             stops at rates/private/eval_psi.f90:68 (#884)",
            zeta.val, beta.val
        )));
    }
    let y = zeta + eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let c3 = -2.0 * zeta;
    let c2 = zeta * zeta;
    let i = f4 + c3 * f3 + c2 * f2;
    let j = f5 + c3 * f4 + c2 * f3;
    Ok((i / beta.pow5(), j / beta.pow6()))
}

/// `do_psi_Iee_and_Jee` (`rates/private/eval_psi.f90:94-160`): phase-space
/// integrals for electron emission ($\beta^-$ decay).
///
/// # Errors
/// Returns [`RatesError::InvalidOption`] when `zeta < beta`, where upstream
/// executes `stop "ECAPTURE:  zeta < beta"` (`eval_psi.f90:114`, issue `#884`).
pub fn psi_iee_and_jee(
    beta: AutoDiffReal2VarOrder1,
    zeta: AutoDiffReal2VarOrder1,
    eta: AutoDiffReal2VarOrder1,
) -> Result<(AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1), RatesError> {
    // `eval_psi.f90:114`: upstream stops the program here (#884).
    if zeta < beta {
        return Err(RatesError::InvalidOption(format!(
            "ECAPTURE:  zeta < beta (zeta = {:e}, beta = {:e}); MESA 26.4.1 \
             stops at rates/private/eval_psi.f90:114 (#884)",
            zeta.val, beta.val
        )));
    }
    let y = zeta - eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let c3 = -2.0 * zeta;
    let c2 = zeta * zeta;
    let mut i = f4 + c3 * f3 + c2 * f2;
    let mut j = f5 + c3 * f4 + c2 * f3;

    let y = beta - eta;
    let f5 = fd_integral(5.0, y);
    let f4 = fd_integral(4.0, y);
    let f3 = fd_integral(3.0, y);
    let f2 = fd_integral(2.0, y);
    let f1 = fd_integral(1.0, y);
    let f0 = fd_integral(0.0, y);

    let c3 = 2.0 * zeta - 4.0 * beta;
    let c2 = 6.0 * beta * beta - 6.0 * beta * zeta + zeta * zeta;
    let c1 =
        -2.0 * beta * (2.0 * beta * beta - 3.0 * beta * zeta + zeta * zeta);
    let c0 = beta * beta * (beta - zeta) * (beta - zeta);
    i = i - (f4 + c3 * f3 + c2 * f2 + c1 * f1 + c0 * f0);

    let c4 = 3.0 * zeta - 5.0 * beta;
    let c3 = 10.0 * beta * beta - 12.0 * beta * zeta + 3.0 * zeta * zeta;
    let c2 = zeta * zeta * zeta - 9.0 * beta * zeta * zeta
        + 18.0 * beta * beta * zeta
        - 10.0 * beta * beta * beta;
    let c1 = beta * (5.0 * beta - 2.0 * zeta) * (beta - zeta) * (beta - zeta);
    // Fortran `-beta*beta*pow3(beta-zeta)` is `-(beta*beta*pow3(...))`;
    // negating the first factor instead gives the same bits.
    let c0 = -beta * beta * (beta - zeta).pow3();
    j = j - (f5 + c4 * f4 + c3 * f3 + c2 * f2 + c1 * f1 + c0 * f0);

    Ok((i / beta.pow5(), j / beta.pow6()))
}
