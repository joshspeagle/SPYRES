// SPDX-License-Identifier: GPL-3.0-or-later
//! Neutral ideal-gas plus Planckian radiation equation of state
//! (`eos/private/ideal.f90`).
//!
//! Evaluates `compute_F_ideal_ion` and `compute_F_rad` in
//! [`AutoDiffReal2VarOrder3`], reduces the free energy via
//! [`crate::free_energy::pack_for_export`], and sets `res[I_MU] = abar` and
//! `res[I_FRAC_IDEAL] = 1.0` matching `get_ideal_for_eosdt` in `ideal.f90`.

use spyres_autodiff::AutoDiffReal2VarOrder3;
use spyres_chem::NuclideCatalog;

use crate::free_energy::{compute_f_ideal_ion, pack_for_export_into};
use crate::types::{
    EosError, EosEvalOutput, I_FRAC_IDEAL, I_MU, NUM_EOS_D_DXA_RESULTS,
};

/// Minimum species mass fraction included in `ideal_eos` (`1e-10`).
pub const IDEAL_MASS_FRACTION_LIMIT: f64 = 1.0e-10;

/// Stub for `get_ideal_alfa` (`eos/private/ideal.f90:34-48`): upstream
/// leaves `intent(out) :: ierr` uninitialized (producing indeterminate return
/// codes under optimization, observed as `-3` in MESA `26.4.1` `libeos.a`,
/// with zero callers inside MESA), so Spyres rejects calls explicitly
/// (`#169`, `#1273`).
pub fn get_ideal_alfa(
    _log_rho: f64,
    _log_t: f64,
    _z: f64,
    _abar: f64,
    _zbar: f64,
) -> Result<(f64, f64, f64), EosError> {
    Err(EosError::InvalidState {
        context: "get_ideal_alfa",
        detail: "upstream eos/private/ideal.f90:34-48 leaves intent(out) ierr uninitialized (#43, #1273)"
            .to_string(),
    })
}

fn select_ideal_weights(
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let species = xa.len().min(weights.len()).min(a.len());
    let mut acmi = Vec::with_capacity(species);
    let mut a_sel = Vec::with_capacity(species);
    let mut select_xa = Vec::with_capacity(species);
    let mut norm = 0.0_f64;
    for j in 0..species {
        if xa[j] > IDEAL_MASS_FRACTION_LIMIT {
            acmi.push(weights[j]);
            a_sel.push(a[j]);
            select_xa.push(xa[j]);
            norm += xa[j];
        }
    }
    let mut ya = Vec::with_capacity(select_xa.len());
    if !select_xa.is_empty() {
        let mut ya_norm = 0.0_f64;
        for (&x, &aj) in select_xa.iter().zip(a_sel.iter()) {
            let yj = (x / norm) / aj;
            ya.push(yj);
            ya_norm += yj;
        }
        for y in &mut ya {
            *y /= ya_norm;
        }
    }
    (acmi, ya)
}

/// Evaluates `ideal_eos` (`eos/private/ideal.f90:107-204`) verbatim into `out`,
/// updating thermodynamic channels `0..19` and `res[I_MU] = abar` while leaving
/// `d_dxa` and blend fraction slots `19..26` untouched (`pack_for_export`
/// `intent(inout)` contract).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `pack_for_export` encounters negative
/// $S$, $E$, or $P_{\mathrm{gas}}$.
pub fn ideal_eos_into(
    temp_in: f64,
    den_in: f64,
    _xfrac: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    let (acmi, ya) = select_ideal_weights(xa, weights, a);
    let temp = AutoDiffReal2VarOrder3::var1(temp_in);
    let den = AutoDiffReal2VarOrder3::var2(den_in);

    let f_ideal_ion = compute_f_ideal_ion(temp, den, abar, &acmi, &ya);
    let zero = AutoDiffReal2VarOrder3::constant(0.0);
    let etaele = AutoDiffReal2VarOrder3::constant(-1.0e99);
    let xnefer = AutoDiffReal2VarOrder3::constant(1.0e-20);

    pack_for_export_into(
        f_ideal_ion,
        zero,
        zero,
        zero,
        temp,
        den,
        xnefer,
        etaele,
        abar,
        zbar,
        zero,
        zero,
        zero,
        out,
    )?;
    out.res[I_MU] = abar;
    Ok(())
}

/// Evaluates `get_ideal_eos_results` (`eos/private/ideal.f90:82-105`) verbatim
/// into `out`, calling [`ideal_eos_into`] and zeroing `out.d_dxa` without
/// touching blend fraction slots `19..26`.
///
/// # Errors
/// Propagates [`ideal_eos_into`] errors.
pub fn get_ideal_eos_results_into(
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    _log_rho: f64,
    t: f64,
    _log_t: f64,
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    let _ = z;
    ideal_eos_into(t, rho, x, abar, zbar, xa, weights, a, out)?;
    out.d_dxa.fill([0.0; NUM_EOS_D_DXA_RESULTS]);
    Ok(())
}

/// Evaluates `get_ideal_for_eosdt` (`eos/private/ideal.f90:50-80`) verbatim
/// into `out`, setting `I_FRAC_IDEAL = 1.0` and returning `skip = false`.
///
/// # Errors
/// Propagates [`get_ideal_eos_results_into`] errors.
pub fn get_ideal_for_eosdt_into(
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
    out: &mut EosEvalOutput,
) -> Result<bool, EosError> {
    get_ideal_eos_results_into(
        z, x, abar, zbar, rho, log_rho, t, log_t, xa, weights, a, out,
    )?;
    out.set_single_component_fraction(I_FRAC_IDEAL);
    Ok(false)
}

/// Evaluate the neutral ideal-gas + radiation EOS directly from species mass
/// fractions `xa`, atomic weights `weights` ($\mathrm{amu}$), and baryon
/// numbers `a` (`ideal_eos` in `eos/private/ideal.f90:107-204`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if no species exceed
/// [`IDEAL_MASS_FRACTION_LIMIT`] or if $T \le 0$, $\rho \le 0$, or $\bar{A}
/// \le 0$.
pub fn eval_ideal_eos_from_weights(
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
) -> Result<EosEvalOutput, EosError> {
    if temp_in <= 0.0 || den_in <= 0.0 || abar <= 0.0 {
        return Err(EosError::InvalidState {
            context: "eval_ideal_eos_from_weights",
            detail: format!(
                "invalid state (T={temp_in:e}, rho={den_in:e}, abar={abar:e})"
            ),
        });
    }
    let species = xa.len().min(weights.len()).min(a.len());
    let mut norm = 0.0_f64;
    let mut count = 0_usize;
    for &x_val in xa.iter().take(species) {
        if x_val > IDEAL_MASS_FRACTION_LIMIT {
            norm += x_val;
            count += 1;
        }
    }
    if count == 0 || norm <= 0.0 {
        return Err(EosError::InvalidState {
            context: "eval_ideal_eos_from_weights",
            detail: "no species with xa > 1e-10".to_string(),
        });
    }

    let mut out = EosEvalOutput::zeros(0);
    let _skip = get_ideal_for_eosdt_into(
        0.0,
        0.0,
        abar,
        zbar,
        den_in,
        spyres_math::log10(den_in),
        temp_in,
        spyres_math::log10(temp_in),
        xa,
        weights,
        a,
        &mut out,
    )?;
    Ok(out)
}

/// Evaluate the neutral ideal-gas + radiation EOS from species mass fractions
/// `xa` and 1-based MESA `chem_id` identifiers (`get_ideal_for_eosdt` in
/// `eos/private/ideal.f90`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `xa` and `chem_id` have mismatched
/// lengths, any `chem_id` is unknown, or thermodynamic inputs are non-positive.
pub fn eval_ideal_eos(
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    chem_id: &[usize],
) -> Result<EosEvalOutput, EosError> {
    if xa.len() != chem_id.len() {
        return Err(EosError::InvalidState {
            context: "eval_ideal_eos",
            detail: format!(
                "xa length ({}) != chem_id length ({})",
                xa.len(),
                chem_id.len()
            ),
        });
    }
    let catalog = NuclideCatalog::builtin_ref();
    let n = xa.len();
    if n <= 32 {
        let mut w_buf = [0.0_f64; 32];
        let mut a_buf = [0.0_f64; 32];
        for (idx, &cid) in chem_id.iter().enumerate() {
            let entry = catalog.get_by_id(cid).ok_or_else(|| {
                EosError::InvalidState {
                    context: "eval_ideal_eos",
                    detail: format!("unknown chem_id {cid}"),
                }
            })?;
            w_buf[idx] = entry.w;
            a_buf[idx] = entry.z_plus_n as f64;
        }
        return eval_ideal_eos_from_weights(
            temp_in,
            den_in,
            abar,
            zbar,
            xa,
            &w_buf[..n],
            &a_buf[..n],
        );
    }
    let mut weights = Vec::with_capacity(n);
    let mut a = Vec::with_capacity(n);
    for &cid in chem_id {
        let entry =
            catalog
                .get_by_id(cid)
                .ok_or_else(|| EosError::InvalidState {
                    context: "eval_ideal_eos",
                    detail: format!("unknown chem_id {cid}"),
                })?;
        weights.push(entry.w);
        a.push(entry.z_plus_n as f64);
    }
    eval_ideal_eos_from_weights(temp_in, den_in, abar, zbar, xa, &weights, &a)
}

#[cfg(test)]
mod tests {
    use super::{
        get_ideal_eos_results_into, get_ideal_for_eosdt_into, ideal_eos_into,
    };
    use crate::types::{EosEvalOutput, I_FRAC_HELM, I_FRAC_IDEAL, I_MU};

    #[test]
    fn test_ideal_into_variants_preserve_or_clear_expected_slots() {
        let mut out = EosEvalOutput::zeros(2);
        out.res[I_FRAC_HELM] = 0.5;
        out.d_dxa[0] = [1.25, -0.75];
        out.d_dxa[1] = [0.5, 0.25];

        ideal_eos_into(
            1.0e5,
            1.0e-2,
            0.7,
            1.3,
            1.1,
            &[0.7, 0.3],
            &[1.007825, 4.002603],
            &[1.0, 4.0],
            &mut out,
        )
        .expect("ideal_eos_into");
        assert_eq!(out.res[I_MU], 1.3);
        assert_eq!(out.res[I_FRAC_HELM], 0.5);
        assert_eq!(out.d_dxa[0], [1.25, -0.75]);

        get_ideal_eos_results_into(
            0.0,
            0.7,
            1.3,
            1.1,
            1.0e-2,
            -2.0,
            1.0e5,
            5.0,
            &[0.7, 0.3],
            &[1.007825, 4.002603],
            &[1.0, 4.0],
            &mut out,
        )
        .expect("get_ideal_eos_results_into");
        assert_eq!(out.res[I_FRAC_HELM], 0.5);
        assert_eq!(out.d_dxa, vec![[0.0, 0.0]; 2]);

        let skip = get_ideal_for_eosdt_into(
            0.0,
            0.7,
            1.3,
            1.1,
            1.0e-2,
            -2.0,
            1.0e5,
            5.0,
            &[0.7, 0.3],
            &[1.007825, 4.002603],
            &[1.0, 4.0],
            &mut out,
        )
        .expect("get_ideal_for_eosdt_into");
        assert!(!skip);
        assert_eq!(out.res[I_FRAC_HELM], 0.0);
        assert_eq!(out.res[I_FRAC_IDEAL], 1.0);
    }
}
