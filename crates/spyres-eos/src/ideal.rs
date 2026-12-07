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

fn with_ideal_weights<R>(
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
    f: impl FnOnce(&[f64], &[f64]) -> R,
) -> R {
    let species = xa.len().min(weights.len()).min(a.len());
    let populate = |acmi: &mut [f64],
                    a_sel: &mut [f64],
                    select_xa: &mut [f64],
                    ya: &mut [f64]| {
        let mut n = 0_usize;
        let mut norm = 0.0_f64;
        for j in 0..species {
            if xa[j] > IDEAL_MASS_FRACTION_LIMIT {
                acmi[n] = weights[j];
                a_sel[n] = a[j];
                select_xa[n] = xa[j];
                norm += xa[j];
                n += 1;
            }
        }
        if n > 0 {
            let mut ya_norm = 0.0_f64;
            for idx in 0..n {
                let yj = (select_xa[idx] / norm) / a_sel[idx];
                ya[idx] = yj;
                ya_norm += yj;
            }
            for y in &mut ya[..n] {
                *y /= ya_norm;
            }
        }
        n
    };
    if species <= 32 {
        let mut acmi = [0.0_f64; 32];
        let mut a_sel = [0.0_f64; 32];
        let mut select_xa = [0.0_f64; 32];
        let mut ya = [0.0_f64; 32];
        let n = populate(&mut acmi, &mut a_sel, &mut select_xa, &mut ya);
        return f(&acmi[..n], &ya[..n]);
    }
    let mut acmi = vec![0.0_f64; species];
    let mut a_sel = vec![0.0_f64; species];
    let mut select_xa = vec![0.0_f64; species];
    let mut ya = vec![0.0_f64; species];
    let n = populate(&mut acmi, &mut a_sel, &mut select_xa, &mut ya);
    f(&acmi[..n], &ya[..n])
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
    let temp = AutoDiffReal2VarOrder3::var1(temp_in);
    let den = AutoDiffReal2VarOrder3::var2(den_in);

    let f_ideal_ion = with_ideal_weights(xa, weights, a, |acmi, ya| {
        compute_f_ideal_ion(temp, den, abar, acmi, ya)
    });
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
/// Returns [`EosError::InvalidState`] if `pack_for_export` encounters negative
/// $S$, $E$, or $P_{\mathrm{gas}}$.
pub fn eval_ideal_eos_from_weights(
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    weights: &[f64],
    a: &[f64],
) -> Result<EosEvalOutput, EosError> {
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
/// lengths, any `chem_id` is unknown, or `pack_for_export` rejects negative
/// $S$, $E$, or $P_{\mathrm{gas}}$.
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

        // Verify 25-species stack fast path matches 40-species heap fallback
        // (`species > 32`) bit-for-bit when extra species are below threshold.
        let mut xa25 = vec![1.0e-12_f64; 25];
        xa25[0] = 0.7;
        xa25[1] = 0.3;
        let w25 = vec![4.002603_f64; 25];
        let a25 = vec![4.0_f64; 25];
        let mut out25 = EosEvalOutput::zeros(0);
        ideal_eos_into(
            1.0e5, 1.0e-2, 0.7, 1.3, 1.1, &xa25, &w25, &a25, &mut out25,
        )
        .expect("25sp ideal_eos_into");

        let mut xa40 = vec![1.0e-12_f64; 40];
        xa40[0] = 0.7;
        xa40[1] = 0.3;
        let w40 = vec![4.002603_f64; 40];
        let a40 = vec![4.0_f64; 40];
        let mut out40 = EosEvalOutput::zeros(0);
        ideal_eos_into(
            1.0e5, 1.0e-2, 0.7, 1.3, 1.1, &xa40, &w40, &a40, &mut out40,
        )
        .expect("40sp ideal_eos_into");
        for (a, b) in out25.res.iter().zip(out40.res.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
