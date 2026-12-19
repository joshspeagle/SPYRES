// SPDX-License-Identifier: GPL-3.0-or-later
//! Constant-density variable-temperature one-zone nuclear burner
//! (`burn_1_zone_const_density`) coupling molar abundances $Y_i = X_i / A_i$
//! and $\ln T$ at fixed mass density $\rho$ via `eosDT_get` and the
//! Bader-Deuflhard semi-implicit midpoint integrator (`netint`) from
//! `net/private/net_burn_const_density.f90`.

use spyres_autodiff::f_max_mesa;
use spyres_chem::{get_composition_info, NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{LN10, QCONV};
use spyres_eos::{eos_dt_get_with_logs, EosConfig, HelmTable, I_CV, I_ETA};
use spyres_math::exp10;
use spyres_rates::{OtherScreening, Screening, ScreeningMode};
use spyres_utils::is_bad;

use crate::burn::{
    collect_aion, compute_post_burn_energetics, unpack_clamped_molar_y,
    OneZoneStepBuf,
};
use crate::burn_stepper::netint;
use crate::derivs::{eval_net_with_work_and_qs, with_thread_local_work};
use crate::derivs_support::NetWorkOutputs;
use crate::types::{NetError, NetGeneralInfo};
use crate::Quad;

/// Configuration inputs for [`burn_1_zone_const_density`].
#[derive(Debug, Clone)]
pub struct BurnConstDensityInput<'a> {
    /// Starting integration time $t_{\mathrm{start}}$ ($\mathrm{s}$).
    pub t_start: f64,
    /// Ending integration time $t_{\mathrm{end}}$ ($\mathrm{s}$).
    pub t_end: f64,
    /// Initial mass fractions `starting_x` (`[species]`).
    pub starting_x: &'a [f64],
    /// Initial $\log_{10}(T_0 / \mathrm{K})$ (`starting_log10T`).
    pub starting_log10_t: f64,
    /// Fixed $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$ (`log10Rho`).
    pub log10_rho: f64,
    /// Per-reaction rate multipliers (`[num_reactions]`).
    pub rate_factors: &'a [f64],
    /// Global weak-reaction multiplier.
    pub weak_rate_factor: f64,
    /// Plasma screening prescription (`ScreeningMode`).
    pub screening_mode: ScreeningMode,
    /// Suggested initial step size (`stptry_in`). Ignored, as upstream
    /// replaces it with `max(start * 1e-10, 1e-16)`
    /// (`net_burn_const_density.f90:257-258`).
    pub stptry_in: f64,
    /// Maximum allowed number of integration substeps (`max_steps`).
    pub max_steps: usize,
    /// Relative integration error tolerance (`eps`, e.g., `1e-5`).
    pub eps: f64,
    /// Abundance scaling floor (`odescal`, e.g., `1e-5`).
    pub odescal: f64,
}

/// Output of [`burn_1_zone_const_density`].
#[derive(Debug, Clone)]
pub struct BurnConstDensityOutput {
    /// Final mass fractions `ending_x` (`[species]`).
    pub ending_x: Vec<f64>,
    /// Final $\log_{10}(T_{\mathrm{end}} / \mathrm{K})$ (`ending_log10T`).
    pub ending_log10_t: f64,
    /// Final category-resolved nuclear energy generation rates (`[NUM_CATEGORIES]`).
    pub eps_nuc_categories: [f64; NUM_CATEGORIES],
    /// Time-averaged nuclear energy generation rate ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub avg_eps_nuc: f64,
    /// Final thermal + weak neutrino loss rate ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps_neu_total: f64,
    /// Total number of right-hand side evaluations (`nfcn`).
    pub nfcn: usize,
    /// Total number of Jacobian evaluations (`njac`).
    pub njac: usize,
    /// Total number of substeps taken (`nstep`).
    pub nstep: usize,
    /// Number of accepted steps without retry (`naccpt`).
    pub naccpt: usize,
    /// Number of retried steps (`nrejct`).
    pub nrejct: usize,
}

/// Integrates a single zone over $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ at
/// constant mass density $\rho = 10^{\log_{10}\rho}$ while co-evolving
/// $\mathrm{d}\ln T/\mathrm{d}t = \epsilon_{\mathrm{nuc}} / (C_V T)$ using the
/// Bader-Deuflhard semi-implicit midpoint rule (`burn_const_density_1_zone` in
/// `net/private/net_burn_const_density.f90:74-500`).
///
/// # Errors
/// Returns [`NetError`] if EOS evaluation, network evaluation, or stiff ODE
/// integration fails.
pub fn burn_1_zone_const_density(
    g: &NetGeneralInfo,
    ht: &HelmTable,
    eos_cfg: &EosConfig,
    input: &BurnConstDensityInput<'_>,
) -> Result<BurnConstDensityOutput, NetError> {
    burn_1_zone_const_density_with_qs(g, ht, eos_cfg, input, &[], &[])
}

/// Integrates a single zone at constant mass density while threading optional
/// caller-supplied `reaction_qs` and `reaction_neu_qs` tables (`#731`).
///
/// # Errors
/// Returns [`NetError`] if EOS evaluation, network evaluation, Q-table indexing,
/// or stiff ODE integration fails.
pub fn burn_1_zone_const_density_with_qs(
    g: &NetGeneralInfo,
    ht: &HelmTable,
    eos_cfg: &EosConfig,
    input: &BurnConstDensityInput<'_>,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
) -> Result<BurnConstDensityOutput, NetError> {
    burn_1_zone_const_density_with_screening(
        g,
        ht,
        eos_cfg,
        input,
        reaction_qs,
        reaction_neu_qs,
        None,
    )
}

/// [`burn_1_zone_const_density_with_qs`] with the rates' `other_screening`
/// routine: when `other_screening` is `Some`, every rate evaluation screens
/// with it in place of `input.screening_mode`, as an associated
/// `rates_other_screening` does (`rates/public/rates_lib.f90:632-633`,
/// installed by `do_net` at `star/private/net.f90:79-82`).
///
/// # Errors
/// As [`burn_1_zone_const_density_with_qs`], and any error the hook returns.
pub fn burn_1_zone_const_density_with_screening(
    g: &NetGeneralInfo,
    ht: &HelmTable,
    eos_cfg: &EosConfig,
    input: &BurnConstDensityInput<'_>,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    other_screening: Option<&dyn OtherScreening>,
) -> Result<BurnConstDensityOutput, NetError> {
    let species = g.num_isos;
    if input.starting_x.len() != species {
        return Err(NetError::IntegrationError(format!(
            "starting_x length {} != species {species}",
            input.starting_x.len()
        )));
    }
    let nvar = species + 1;
    let nuclides = NuclideCatalog::builtin_ref();
    let aion = collect_aion(nuclides, &g.chem_id)?;
    let mut ending_y = vec![0.0_f64; nvar];
    for i in 0..species {
        ending_y[i] = input.starting_x[i] / aion[i];
    }
    ending_y[species] = input.starting_log10_t * LN10;

    let lg_rho = input.log10_rho;
    let rho = exp10(lg_rho);
    let start = input.t_start;
    let stopp = input.t_end;
    // Upstream overwrites `stptry_in` (`net/private/net_burn_const_density.f90:257-258`).
    // MESA 26.4.1 object __net_burn_const_density_MOD_burn_const_density_1_zone+0x16c1:
    // `maxsd` operand order (#1301).
    let stptry = f_max_mesa(start * 1.0e-10, 1.0e-16);
    let stpmin = stptry * 1.0e-12;

    let mut step_buf = OneZoneStepBuf::new(species);
    let mut dens_dfdy = vec![0.0_f64; nvar * nvar];
    let mut dmat = vec![0.0_f64; nvar * nvar];

    let mut nfcn = 0_usize;
    let mut njac = 0_usize;

    let eval_step = |time: f64,
                     y: &mut [f64],
                     f_out: Option<&mut [f64]>,
                     dfdy_out: Option<&mut [f64]>,
                     buf: &mut OneZoneStepBuf|
     -> Result<(), NetError> {
        unpack_clamped_molar_y(time, y, &aion, &mut buf.x_buf)?;
        if is_bad(y[species]) {
            return Err(NetError::IntegrationError(format!(
                "bad lnT={} at time={time}",
                y[species]
            )));
        }

        let lg_t = y[species] / LN10;
        let temp = exp10(lg_t);

        let comp =
            get_composition_info(nuclides, &g.chem_id, &buf.x_buf, false)
                .map_err(|e| NetError::IntegrationError(e.to_string()))?;

        // `get_eos_info_for_burn_at_const_density(..., Rho, lgRho, T, lgT, ...)`
        // (`net/private/net_burn_const_density.f90:398-401,488`): upstream does
        // not guard `Cv <= 0` ahead of time; `is_bad(dfdy(nvar, nvar))` catches
        // singular `1 / Cv`.
        // A failed `eosDT_get` writes `'failed in eosDT_get'` unconditionally
        // and returns its ierr (`star/private/struct_burn_mix.f90:1159-1167`).
        let eos = eos_dt_get_with_logs(
            ht, rho, lg_rho, temp, lg_t, &g.chem_id, &buf.x_buf, eos_cfg,
        )
        .map_err(|e| {
            println!(" failed in eosDT_get");
            NetError::IntegrationError(e.to_string())
        })?;
        let cv = eos.res[I_CV];
        let d_cv_dlnt = eos.d_dln_t[I_CV];
        let eta = eos.res[I_ETA];
        let d_eta_dlnt = eos.d_dln_t[I_ETA];
        let d_eta_dlnrho = 0.0;

        let dxdt_only = dfdy_out.is_none();
        let (cats, eps_neu_total) = with_thread_local_work(g, |w| {
            let (eps_nuc, d_eps_nuc_dt, _deps_drho, eps_neu) =
                eval_net_with_work_and_qs(
                    g,
                    w,
                    &mut buf.dydt_buf,
                    dxdt_only,
                    &buf.x_buf,
                    temp,
                    lg_t,
                    rho,
                    lg_rho,
                    comp.abar,
                    comp.zbar,
                    comp.z2bar,
                    comp.ye,
                    eta,
                    d_eta_dlnt,
                    d_eta_dlnrho,
                    input.rate_factors,
                    input.weak_rate_factor,
                    reaction_qs,
                    reaction_neu_qs,
                    Screening::new(input.screening_mode, other_screening),
                    g.use_3a_fl87,
                    g.use_suzuki_weak_rates,
                )?;
            let cats = match w.outputs() {
                NetWorkOutputs::DirectCgs {
                    eps_nuc_categories,
                    d_eps_nuc_dx,
                    dxdt,
                    d_dxdt_dx,
                    ..
                } => {
                    if let Some(f) = f_out {
                        for j in 0..species {
                            f[j] = dxdt[j] / aion[j];
                        }
                        f[species] = eps_nuc / (cv * temp);
                    }
                    if let Some(dfdy) = dfdy_out {
                        let d_dxdt_dx = d_dxdt_dx.ok_or_else(|| {
                            NetError::unset_after_just_dxdt("d_dxdt_dx")
                        })?;
                        let d_eps_nuc_dx = d_eps_nuc_dx.ok_or_else(|| {
                            NetError::unset_after_just_dxdt("d_eps_nuc_dx")
                        })?;
                        let d_eps_nuc_dt = d_eps_nuc_dt.ok_or_else(|| {
                            NetError::unset_after_just_dxdt("d_eps_nuc_dT")
                        })?;
                        for i in 0..species {
                            let row_n = i * nvar;
                            let row_s = i * species;
                            let a_i = aion[i];
                            for j in 0..species {
                                dfdy[row_n + j] =
                                    d_dxdt_dx[row_s + j] * aion[j] / a_i;
                            }
                            // Exact `net_burn_const_density.f90:476` (= 0).
                            dfdy[row_n + species] = 0.0;
                        }
                        for j in 0..species {
                            dfdy[species * nvar + j] =
                                d_eps_nuc_dx[j] / (cv * temp);
                        }
                        let df_t_t = d_eps_nuc_dt / cv
                            - (1.0 + d_cv_dlnt / cv) * eps_nuc / (cv * temp);
                        if is_bad(df_t_t) {
                            return Err(NetError::IntegrationError(format!(
                                "bad dfdy[nvar,nvar]={df_t_t} \
                                 in burn_1_zone_const_density"
                            )));
                        }
                        dfdy[species * nvar + species] = df_t_t;
                    }
                    *eps_nuc_categories
                }
                NetWorkOutputs::Molar {
                    eps_nuc_categories_mev,
                    d_eps_nuc_dy,
                    d_dydt_dy,
                    ..
                } => {
                    if let Some(f) = f_out {
                        for j in 0..species {
                            f[j] = molar_f(aion[j], buf.dydt_buf[j][0]);
                        }
                        f[species] = eps_nuc / (cv * temp);
                    }
                    if let Some(dfdy) = dfdy_out {
                        let d_eps_nuc_dt = d_eps_nuc_dt.ok_or_else(|| {
                            NetError::unset_after_just_dxdt("d_eps_nuc_dT")
                        })?;
                        for i in 0..species {
                            let row_n = i * nvar;
                            let row_s = i * species;
                            let a_i = aion[i];
                            for j in 0..species {
                                dfdy[row_n + j] = molar_dfdy(
                                    d_dydt_dy[row_s + j],
                                    a_i,
                                    aion[j],
                                );
                            }
                            // Exact `net_burn_const_density.f90:476` (= 0).
                            dfdy[row_n + species] = 0.0;
                        }
                        for j in 0..species {
                            dfdy[species * nvar + j] =
                                (QCONV * d_eps_nuc_dy[j] / aion[j])
                                    / (cv * temp);
                        }
                        let df_t_t = d_eps_nuc_dt / cv
                            - (1.0 + d_cv_dlnt / cv) * eps_nuc / (cv * temp);
                        if is_bad(df_t_t) {
                            return Err(NetError::IntegrationError(format!(
                                "bad dfdy[nvar,nvar]={df_t_t} \
                                 in burn_1_zone_const_density"
                            )));
                        }
                        dfdy[species * nvar + species] = df_t_t;
                    }
                    let mut cats = [0.0_f64; NUM_CATEGORIES];
                    for c in 0..NUM_CATEGORIES {
                        cats[c] = QCONV * eps_nuc_categories_mev[c];
                    }
                    cats
                }
            };
            Ok::<_, NetError>((cats, eps_neu))
        })?;

        buf.last_eval = Some((cats, eps_neu_total));
        Ok(())
    };

    let (naccpt, nrejct, nstep) = netint(
        start,
        stptry,
        stpmin,
        input.max_steps,
        stopp,
        &mut ending_y,
        input.eps,
        species,
        nvar,
        input.odescal,
        &mut dens_dfdy,
        &mut dmat,
        &mut step_buf,
        &mut |time, y, f, w| {
            nfcn += 1;
            eval_step(time, y, Some(f), None, w)
        },
        &mut |time, y, dfdy, w| {
            njac += 1;
            eval_step(time, y, None, Some(dfdy), w)
        },
    )?;

    let (eps_nuc_categories, eps_neu_total) =
        step_buf.last_eval.ok_or_else(|| {
            NetError::IntegrationError(
                "no eval_net result in burn_1_zone_const_density".to_string(),
            )
        })?;
    let (ending_x, avg_eps_nuc) = compute_post_burn_energetics(
        nuclides,
        &g.chem_id,
        &aion,
        input.starting_x,
        &ending_y,
        stopp - start,
        eps_neu_total,
    )?;
    let ending_log10_t = ending_y[species] / LN10;

    Ok(BurnConstDensityOutput {
        ending_x,
        ending_log10_t,
        eps_nuc_categories,
        avg_eps_nuc,
        eps_neu_total,
        nfcn,
        njac,
        nstep,
        naccpt,
        nrejct,
    })
}

/// `f(j) = dxdt(j)/aion(j)` (`net/private/net_burn_const_density.f90:459`)
/// from the molar rate: `store_partials` forms `dxdt(i) = Z_plus_N*dydt(i_rate,i)`
/// with the quad-precision `dydt` and stores it as `real(dp)`
/// (`net/private/net_eval.f90:566`). The round trip through `aion` is not
/// the identity for `aion` that are not powers of two.
fn molar_f(aion_j: f64, dydt: Quad) -> f64 {
    let dxdt_j = (Quad::from_f64(aion_j) * dydt).to_f64();
    dxdt_j / aion_j
}

/// `dfdy(i,j) = d_dxdt_dx(i,j)*aion(j)/aion(i)`
/// (`net/private/net_burn_const_density.f90:468`) from
/// `d_dxdt_dx(i,j) = d_dydt_dy(i,j)*Z_plus_N(i)/Z_plus_N(j)`
/// (`net/private/net_eval.f90:570-571`).
fn molar_dfdy(d_dydt_dy: f64, a_i: f64, a_j: f64) -> f64 {
    let d_dxdt_dx = d_dydt_dy * a_i / a_j;
    d_dxdt_dx * a_j / a_i
}

#[cfg(test)]
#[path = "unit_tests/inline/burn_const_density.rs"]
mod tests;
