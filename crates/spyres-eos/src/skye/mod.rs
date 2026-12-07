//! `Skye` fully ionized degenerate/non-degenerate equation of state
//! (`eos/private/skye.f90`, `skye_ideal.f90`, `skye_coulomb*.f90`, and
//! `skye_thermodynamics.f90`).
//!
//! Reference: Jermyn, Schwab, Bauer, Timmes & Potekhin (2021), ApJ, 913, 72.

pub mod coulomb;
pub mod coulomb_liquid;
pub mod coulomb_solid;

pub use coulomb::{
    decide_phase, extrapolate_free_energy, nonideal_corrections,
    ocp_free_energy, SkyeNonidealOutput,
};
pub use coulomb_solid::SkyeSolidMixingRule;

use rayon::prelude::*;
use spyres_autodiff::{AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder3};
use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, KERG, MP};

use crate::blend::{is_contained, min_distance_to_polygon};
use crate::free_energy::{
    compute_f_ideal_ion, compute_f_rad, compute_xne, pack_for_export_into,
};
use crate::helm::HelmTable;
use crate::ion_offset::compute_ion_offset_from_za;
use crate::types::{
    EosError, EosEvalOutput, I_FRAC_SKYE, NUM_EOS_D_DXA_RESULTS,
};

/// Configuration controls for the `Skye` equation of state (`eos.defaults`).
#[derive(
    Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct SkyeConfig {
    /// Minimum species mass fraction included in `Skye` (`1e-4`).
    pub mass_fraction_limit_for_skye: f64,
    /// Offset ideal ion free energy so neutral ground-state energy is zero (`true`).
    pub skye_use_ion_offsets: bool,
    /// Minimum `\Gamma_i` for solid fit before boundary extrapolation (`170.0`).
    pub skye_min_gamma_for_solid: f64,
    /// Maximum `\Gamma_i` for liquid fit before boundary extrapolation (`200.0`).
    pub skye_max_gamma_for_liquid: f64,
    /// Solid linear-mixing-rule prescription (`Pc` or `Ogata`).
    pub skye_solid_mixing_rule: SkyeSolidMixingRule,
    /// Use rectangular `logRho`/`logT` blend instead of 8-vertex polygon (`false`).
    pub use_simple_skye_blends: bool,
    /// Rectangular blend lower density bound for any `Skye` (`2.3`).
    pub log_rho_min_for_any_skye: f64,
    /// Rectangular blend density bound for pure `Skye` (`2.4`).
    pub log_rho_min_for_all_skye: f64,
    /// Rectangular blend lower temperature bound for any `Skye` (`7.2`).
    pub log_t_min_for_any_skye: f64,
    /// Rectangular blend temperature bound for pure `Skye` (`7.4`).
    pub log_t_min_for_all_skye: f64,
}

impl Default for SkyeConfig {
    fn default() -> Self {
        Self {
            mass_fraction_limit_for_skye: 1.0e-4,
            skye_use_ion_offsets: true,
            skye_min_gamma_for_solid: 170.0,
            skye_max_gamma_for_liquid: 200.0,
            skye_solid_mixing_rule: SkyeSolidMixingRule::Pc,
            use_simple_skye_blends: false,
            log_rho_min_for_any_skye: f64::from(2.3_f32),
            log_rho_min_for_all_skye: f64::from(2.4_f32),
            log_t_min_for_any_skye: f64::from(7.2_f32),
            log_t_min_for_all_skye: f64::from(7.4_f32),
        }
    }
}

/// Evaluate `Get_Skye_alfa` (`eos/private/skye.f90:36-117`) using the 8-vertex
/// `(logRho, logT)` polygon and `quintic_blend` distance. Returns
/// `(alfa, d_alfa_dlogT, d_alfa_dlogRho)` where `alfa = 0` inside the `Skye`
/// polygon (pure `Skye`) and `alfa = 1` outside (no `Skye`).
#[must_use]
pub fn get_skye_alfa(
    ht: &HelmTable,
    log_rho: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
) -> (f64, f64, f64) {
    let skye_blend_width = 0.1_f64;
    // Upstream evaluates `1d5 * pow2(zbar)` and `abar * pow3(zbar)`
    // (`eos/private/skye.f90:69`, `eos/private/skye.f90:73-74`,
    // `eos/private/skye.f90:77`), where `pow2` and `pow3` associate as
    // `1d5 * (zbar * zbar)` and `abar * ((zbar * zbar) * zbar)`
    // (`math/private/math_pown.f90:74-91`) rather than left-to-right.
    let t_ion = spyres_autodiff::f_max_mesa(
        spyres_math::log10(1.0e5 * spyres_math::pow2(zbar)),
        7.3,
    ) + skye_blend_width;
    let rho_ion = spyres_autodiff::f_max_mesa(
        spyres_math::log10(abar * spyres_math::pow3(zbar)),
        2.3,
    ) + skye_blend_width;
    let rad_log =
        spyres_math::log10(abar * MP * CRAD / (3.0 * KERG * (zbar + 1.0)));

    let bounds: [[f64; 2]; 8] = [
        [ht.logdlo, 8.3],
        [ht.logdlo, t_ion],
        [rho_ion, t_ion],
        [rho_ion, ht.logtlo],
        [ht.logdhi, ht.logtlo],
        [ht.logdhi, ht.logthi],
        [3.0 * ht.logthi + rad_log - 6.0, ht.logthi],
        [3.0 * 8.3 + rad_log - 6.0, 8.3],
    ];

    let p = [
        AutoDiffReal2VarOrder1::var1(log_rho),
        AutoDiffReal2VarOrder1::var2(log_t),
    ];
    let contained = is_contained(&bounds, p);
    let mut dist = min_distance_to_polygon(&bounds, p);
    if contained {
        dist = -dist;
    }
    dist = dist / skye_blend_width;
    let blend = dist.max_scalar(0.0).min_scalar(1.0);
    (blend.val, blend.d1[1], blend.d1[0])
}

/// Evaluate `Get_Skye_alfa_simple` (`eos/private/skye.f90:120-173`) using
/// rectangular `logRho` and `logT` ramps. Returns
/// `(alfa, d_alfa_dlogT, d_alfa_dlogRho)`.
///
/// # Errors
/// Returns [`EosError::InvalidState`] on non-finite or non-ordered inputs or
/// thresholds where upstream `eos/private/skye.f90:148-166` leaves
/// `blend_logT`/`blend_logRho` uninitialized (`#169`, `#1272`).
pub fn get_skye_alfa_simple(
    config: &SkyeConfig,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), EosError> {
    let log_rho_auto = AutoDiffReal2VarOrder1::var1(log_rho);
    let log_t_auto = AutoDiffReal2VarOrder1::var2(log_t);

    let blend_log_t = if log_t_auto.val < config.log_t_min_for_any_skye {
        AutoDiffReal2VarOrder1::zero()
    } else if log_t_auto.val <= config.log_t_min_for_all_skye {
        (log_t_auto - config.log_t_min_for_any_skye)
            / (config.log_t_min_for_all_skye - config.log_t_min_for_any_skye)
    } else if log_t_auto.val > config.log_t_min_for_all_skye {
        AutoDiffReal2VarOrder1::constant(1.0)
    } else {
        return Err(EosError::InvalidState {
            context: "get_skye_alfa_simple",
            detail: format!(
                "non-ordered logT={log_t} against [{}, {}] leaves blend_logT uninitialized in eos/private/skye.f90:148-156 (#43, #1272)",
                config.log_t_min_for_any_skye, config.log_t_min_for_all_skye
            ),
        });
    };

    let blend_log_rho = if log_rho_auto.val < config.log_rho_min_for_any_skye {
        AutoDiffReal2VarOrder1::zero()
    } else if log_rho_auto.val <= config.log_rho_min_for_all_skye {
        (log_rho_auto - config.log_rho_min_for_any_skye)
            / (config.log_rho_min_for_all_skye
                - config.log_rho_min_for_any_skye)
    } else if log_rho_auto.val > config.log_rho_min_for_all_skye {
        AutoDiffReal2VarOrder1::constant(1.0)
    } else {
        return Err(EosError::InvalidState {
            context: "get_skye_alfa_simple",
            detail: format!(
                "non-ordered logRho={log_rho} against [{}, {}] leaves blend_logRho uninitialized in eos/private/skye.f90:158-166 (#43, #1272)",
                config.log_rho_min_for_any_skye, config.log_rho_min_for_all_skye
            ),
        });
    };

    let blend = (-blend_log_rho + 1.0) * (-blend_log_t + 1.0);
    Ok((blend.val, blend.d1[1], blend.d1[0]))
}

/// Forwarding alias for [`get_skye_alfa_simple`] (`#169`, `#1272`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] under the same conditions as
/// [`get_skye_alfa_simple`].
#[inline]
pub fn try_get_skye_alfa_simple(
    config: &SkyeConfig,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), EosError> {
    get_skye_alfa_simple(config, log_rho, log_t)
}

fn with_skye_weights<R>(
    mass_fraction_limit: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    f: impl FnOnce(&[f64], &[f64], &[f64]) -> R,
) -> R {
    let species = xa.len().min(z.len()).min(acmi_in.len()).min(a_in.len());
    let populate = |azion: &mut [f64],
                    acmi: &mut [f64],
                    a_sel: &mut [f64],
                    select_xa: &mut [f64],
                    ya: &mut [f64]| {
        let mut n = 0_usize;
        let mut norm = 0.0_f64;
        for j in 0..species {
            if xa[j] > mass_fraction_limit {
                azion[n] = z[j] as f64;
                acmi[n] = acmi_in[j];
                a_sel[n] = a_in[j];
                select_xa[n] = xa[j];
                norm += xa[j];
                n += 1;
            }
        }
        for x in &mut select_xa[..n] {
            *x /= norm;
        }
        let mut ya_norm = 0.0_f64;
        for idx in 0..n {
            let yj = select_xa[idx] / a_sel[idx];
            ya[idx] = yj;
            ya_norm += yj;
        }
        for y in &mut ya[..n] {
            *y /= ya_norm;
        }
        n
    };
    if species <= 32 {
        let mut azion = [0.0_f64; 32];
        let mut acmi = [0.0_f64; 32];
        let mut a_sel = [0.0_f64; 32];
        let mut select_xa = [0.0_f64; 32];
        let mut ya = [0.0_f64; 32];
        let n = populate(
            &mut azion,
            &mut acmi,
            &mut a_sel,
            &mut select_xa,
            &mut ya,
        );
        return f(&azion[..n], &acmi[..n], &ya[..n]);
    }
    let mut azion = vec![0.0_f64; species];
    let mut acmi = vec![0.0_f64; species];
    let mut a_sel = vec![0.0_f64; species];
    let mut select_xa = vec![0.0_f64; species];
    let mut ya = vec![0.0_f64; species];
    let n =
        populate(&mut azion, &mut acmi, &mut a_sel, &mut select_xa, &mut ya);
    f(&azion[..n], &acmi[..n], &ya[..n])
}

/// Evaluate `skye_eos` (`eos/private/skye.f90:276-399`) verbatim into `out`,
/// updating thermodynamic and phase channels `0..19` while preserving
/// caller blend-fraction slots `19..26` and `d_dxa`.
#[allow(clippy::too_many_arguments)]
pub fn skye_eos_into(
    config: &SkyeConfig,
    ht: &HelmTable,
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    let species = xa.len().min(z.len()).min(acmi_in.len()).min(a_in.len());
    let temp = AutoDiffReal2VarOrder3::var1(temp_in);
    let logtemp = temp.log10();
    let den = AutoDiffReal2VarOrder3::var2(den_in);
    let logden = den.log10();

    let ytot1 = 1.0 / abar;
    let ye = ytot1 * zbar;
    let din = ye * den.val;
    let f_rad = compute_f_rad(temp, den);

    let (mut f_ideal_ion, xnefer, coul) = with_skye_weights(
        config.mass_fraction_limit_for_skye,
        xa,
        z,
        acmi_in,
        a_in,
        |azion, acmi, ya| {
            let f_id = compute_f_ideal_ion(temp, den, abar, acmi, ya);
            let xne = compute_xne(den, ytot1, zbar);
            let nonideal = nonideal_corrections(
                ya,
                azion,
                acmi,
                config.skye_min_gamma_for_solid,
                config.skye_max_gamma_for_liquid,
                config.skye_solid_mixing_rule,
                den,
                temp,
                xne,
                abar,
            )?;
            Ok::<_, EosError>((f_id, xne, nonideal))
        },
    )?;

    if config.skye_use_ion_offsets {
        let offset = compute_ion_offset_from_za(
            &xa[..species],
            &z[..species],
            &a_in[..species],
        );
        f_ideal_ion = f_ideal_ion + offset;
    }

    let (f_ele, etaele, _xnefer_table) = ht.compute_ideal_ele(
        temp.val,
        den.val,
        din,
        logtemp.val,
        logden.val,
        zbar,
        ytot1,
        ye,
    );

    pack_for_export_into(
        f_ideal_ion,
        coul.df,
        f_rad,
        f_ele,
        temp,
        den,
        xnefer,
        etaele,
        abar,
        zbar,
        coul.phase,
        coul.latent_ddln_t,
        coul.latent_ddln_rho,
        out,
    )
}

/// Evaluate `Get_Skye_EOS_Results` (`eos/private/skye.f90:208-253`) verbatim
/// into `out`, calling [`skye_eos_into`] and zeroing `out.d_dxa` while keeping
/// blend-fraction slots `19..26` untouched.
#[allow(clippy::too_many_arguments)]
pub fn get_skye_eos_results_into(
    config: &SkyeConfig,
    ht: &HelmTable,
    t: f64,
    rho: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    out: &mut EosEvalOutput,
) -> Result<(), EosError> {
    skye_eos_into(config, ht, t, rho, abar, zbar, xa, z, acmi_in, a_in, out)?;
    out.d_dxa.fill([0.0; NUM_EOS_D_DXA_RESULTS]);
    Ok(())
}

/// Evaluate `get_Skye_for_eosdt` (`eos/private/skye.f90:176-206`) verbatim
/// into `out`, setting `I_FRAC_SKYE = 1.0` and returning `skip = false`.
#[allow(clippy::too_many_arguments)]
pub fn get_skye_for_eosdt_into(
    config: &SkyeConfig,
    ht: &HelmTable,
    t: f64,
    rho: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
    out: &mut EosEvalOutput,
) -> Result<bool, EosError> {
    get_skye_eos_results_into(
        config, ht, t, rho, abar, zbar, xa, z, acmi_in, a_in, out,
    )?;
    out.set_single_component_fraction(I_FRAC_SKYE);
    Ok(false)
}

/// Evaluate `skye_eos` / `get_Skye_for_eosdt` (`eos/private/skye.f90:176-399`)
/// directly from species mass fractions `xa`, integer charges `z`, atomic
/// weights `acmi` (`\mathrm{amu}`), and baryon numbers `a`.
#[allow(clippy::too_many_arguments)]
pub fn eval_skye_eos_from_weights(
    config: &SkyeConfig,
    ht: &HelmTable,
    temp_in: f64,
    den_in: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z: &[usize],
    acmi_in: &[f64],
    a_in: &[f64],
) -> Result<EosEvalOutput, EosError> {
    let mut out = EosEvalOutput::zeros(0);
    let _skip = get_skye_for_eosdt_into(
        config, ht, temp_in, den_in, abar, zbar, xa, z, acmi_in, a_in, &mut out,
    )?;
    Ok(out)
}

/// Evaluate `get_Skye_for_eosdt` from 1-based MESA `chem_id` identifiers and
/// species mass fractions `xa`.
#[allow(clippy::too_many_arguments)]
pub fn eval_skye_eos(
    config: &SkyeConfig,
    ht: &HelmTable,
    rho: f64,
    t: f64,
    abar: f64,
    zbar: f64,
    chem_id: &[usize],
    xa: &[f64],
) -> Result<EosEvalOutput, EosError> {
    if chem_id.len() != xa.len() {
        return Err(EosError::InvalidState {
            context: "eval_skye_eos",
            detail: "chem_id and xa length mismatch".to_string(),
        });
    }
    let catalog = NuclideCatalog::builtin_ref();
    let n = chem_id.len();
    if n <= 32 {
        let mut z_buf = [0_usize; 32];
        let mut ac_buf = [0.0_f64; 32];
        let mut a_buf = [0.0_f64; 32];
        for (idx, &cid) in chem_id.iter().enumerate() {
            let nuc = catalog.get_by_id(cid).ok_or_else(|| {
                EosError::InvalidState {
                    context: "eval_skye_eos",
                    detail: format!("unknown chem_id {cid}"),
                }
            })?;
            z_buf[idx] = nuc.z as usize;
            ac_buf[idx] = nuc.w;
            a_buf[idx] = nuc.z_plus_n as f64;
        }
        return eval_skye_eos_from_weights(
            config,
            ht,
            t,
            rho,
            abar,
            zbar,
            xa,
            &z_buf[..n],
            &ac_buf[..n],
            &a_buf[..n],
        );
    }
    let (z, _, acmi, a) = crate::blend_dt::extract_species_weights(
        catalog,
        chem_id,
        "eval_skye_eos",
    )?;
    eval_skye_eos_from_weights(
        config, ht, t, rho, abar, zbar, xa, &z, &acmi, &a,
    )
}

/// Parallel multi-zone `Skye` evaluation over `n_zones` stellar zones using `rayon`.
#[allow(clippy::too_many_arguments)]
pub fn eval_skye_eos_zones(
    config: &SkyeConfig,
    ht: &HelmTable,
    rho: &[f64],
    t: &[f64],
    abar: &[f64],
    zbar: &[f64],
    xa_flat: &[f64],
    z: &[usize],
    acmi: &[f64],
    a: &[f64],
) -> Result<Vec<EosEvalOutput>, EosError> {
    let n_zones = rho.len();
    let species = z.len();
    if t.len() != n_zones
        || abar.len() != n_zones
        || zbar.len() != n_zones
        || acmi.len() != species
        || a.len() != species
        || xa_flat.len() != n_zones * species
    {
        return Err(EosError::InvalidState {
            context: "eval_skye_eos_zones",
            detail: "zone slice length mismatch".to_string(),
        });
    }
    (0..n_zones)
        .into_par_iter()
        .map(|i| {
            let xa_i = &xa_flat[i * species..(i + 1) * species];
            eval_skye_eos_from_weights(
                config, ht, t[i], rho[i], abar[i], zbar[i], xa_i, z, acmi, a,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{skye_eos_into, SkyeConfig};
    use crate::helm::HelmTable;
    use crate::types::EosEvalOutput;

    #[test]
    fn test_skye_stack_and_heap_species_paths_match_bit_identically() {
        let ht = HelmTable::builtin().expect("builtin HELM");
        let cfg = SkyeConfig {
            skye_use_ion_offsets: false,
            ..SkyeConfig::default()
        };
        let mut xa25 = vec![0.0_f64; 25];
        xa25[0] = 0.5;
        xa25[1] = 0.5;
        let mut z25 = vec![6_usize; 25];
        z25[1] = 8;
        let mut w25 = vec![12.0_f64; 25];
        w25[1] = 16.0;
        let mut out25 = EosEvalOutput::zeros(0);
        skye_eos_into(
            &cfg,
            ht,
            1.0e7,
            1.0e5,
            13.714_285_7,
            6.857_142_8,
            &xa25,
            &z25,
            &w25,
            &w25,
            &mut out25,
        )
        .expect("25sp skye_eos_into");

        let mut xa40 = vec![0.0_f64; 40];
        xa40[0] = 0.5;
        xa40[1] = 0.5;
        let mut z40 = vec![6_usize; 40];
        z40[1] = 8;
        let mut w40 = vec![12.0_f64; 40];
        w40[1] = 16.0;
        let mut out40 = EosEvalOutput::zeros(0);
        skye_eos_into(
            &cfg,
            ht,
            1.0e7,
            1.0e5,
            13.714_285_7,
            6.857_142_8,
            &xa40,
            &z40,
            &w40,
            &w40,
            &mut out40,
        )
        .expect("40sp skye_eos_into");

        for (a, b) in out25.res.iter().zip(out40.res.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
