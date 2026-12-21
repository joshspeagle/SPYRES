// SPDX-License-Identifier: GPL-3.0-or-later
//! The entropy relax of `star/private/relax.f90` at MESA `26.4.1`:
//! `do_relax_entropy` (`relax.f90:694-809`), its hooks
//! (`relax.f90:811-917`) and the `other_energy` routine it installs
//! (`entropy_relax_other_energy`, `relax.f90:919-945`), together with the
//! reader of `do_relax_initial_entropy`
//! (`star/job/run_star_support.f90:2891-3009`).
//!
//! The relax adds the heating $\epsilon_k = (1 - S_k/S^{\mathrm{target}}_k)
//! E_k / (\tau\,\mathrm{secyer})$ to every cell and evolves with burning,
//! mixing and diffusion off, so the entropy profile approaches the target on
//! the timescale $\tau$ (`timescale_for_relax_entropy`).

use spyres_autodiff::f_min_mesa;
use spyres_const::SECYER;
use spyres_interp1d::{interp_pm, interp_values, CubicCoeffs};

use crate::controls::StarError;
use crate::init::relax_driver::{
    do_internal_evolve, setup_before_relax, RelaxHookResult, RelaxHooks,
    RELAX_FINISHED_OKAY,
};
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

/// Termination code of a failed target interpolation. Upstream sets
/// `terminate` without a `termination_code` (`relax.f90:864`).
const ENTROPY_INTERP_FAILED: &str = "relax_entropy_interp_failed";

/// The target entropy profile that `store_rpar` keeps in `rpar`
/// (`star/private/relax.f90:782-808`): the knots `xq` and the
/// piecewise-monotonic cubic `interp_pm` of the target entropy.
#[derive(Debug, Clone)]
pub struct RelaxEntropyTarget {
    /// Exterior mass fraction $x_q$ of each knot (dimensionless, increasing).
    xq: Vec<f64>,
    /// Cubic coefficients of the target entropy
    /// ($k_B\,m_u^{-1}$, as stored in `lnS`) on each interval.
    coeffs: Vec<CubicCoeffs>,
}

impl RelaxEntropyTarget {
    /// `store_rpar` of `do_relax_entropy` (`star/private/relax.f90:782-808`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] when `interp_pm` rejects the knots
    /// (`ierr = op_err`, `relax.f90:803-804`).
    pub fn new(xq: &[f64], entropy: &[f64]) -> Result<Self, StarError> {
        let coeffs = interp_pm(xq, entropy).map_err(|e| {
            StarError::InvalidInput(format!(
                "do_relax_entropy: interp_pm failed \
                 (star/private/relax.f90:803): {e}"
            ))
        })?;
        Ok(Self {
            xq: xq.to_vec(),
            coeffs,
        })
    }

    /// Target entropy at the cell centers of `model`
    /// (`interp_values` at `relax.f90:895-898` and `relax.f90:932-935`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] when `interp_values` fails.
    fn at_cell_centers(
        &self,
        model: &StarModel,
    ) -> Result<Vec<f64>, StarError> {
        let nz = model.nz;
        let dq = &model.dq;
        if nz == 0 || dq.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "relax_entropy: dq length {} < nz {} (star/private/relax.f90:899,935; #169, #1433)",
                dq.len(),
                nz
            )));
        }
        let mut xq = Vec::with_capacity(nz);
        // `xq(1) = dq(1)/2`, `xq(k) = xq(k-1) + (dq(k) + dq(k-1))/2`
        // (`relax.f90:927-930`).
        xq.push(dq[0] / 2.0);
        for k in 1..nz {
            xq.push(xq[k - 1] + (dq[k] + dq[k - 1]) / 2.0);
        }
        interp_values(&self.xq, &self.coeffs, &xq).map_err(|e| {
            StarError::InvalidInput(format!(
                "relax_entropy: interp_values failed \
                 (star/private/relax.f90:935): {e}"
            ))
        })
    }

    /// `entropy_relax_other_energy` (`star/private/relax.f90:919-945`): sets
    /// `extra_heat` from the current `lnS` and `lnE`. Upstream assigns plain
    /// reals to the auto-differentiated `extra_heat`, so the partials of the
    /// heating with respect to $\ln\rho$ and $\ln T$ are zero.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] when the target cannot be
    /// interpolated onto the model.
    pub(crate) fn apply_other_energy(
        &self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let vals = self.at_cell_centers(model)?;
        let timescale = model.job.timescale_for_relax_entropy;
        let nz = model.nz;
        if model.ln_s.len() < nz || model.ln_e.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "entropy_relax_other_energy: short lnS ({}) / lnE ({}) for nz={} \
                 (star/private/relax.f90:941-944; #169, #1433)",
                model.ln_s.len(),
                model.ln_e.len(),
                nz
            )));
        }
        if model.aux.extra_heat.len() != nz {
            model.aux.extra_heat.resize(nz, 0.0);
        }
        if model.aux.d_extra_heat_dlnd.len() != nz {
            model.aux.d_extra_heat_dlnd.resize(nz, 0.0);
        }
        if model.aux.d_extra_heat_dlnt.len() != nz {
            model.aux.d_extra_heat_dlnt.resize(nz, 0.0);
        }
        model.aux.d_extra_heat_dlnd.fill(0.0);
        model.aux.d_extra_heat_dlnt.fill(0.0);
        for k in 0..nz {
            model.aux.extra_heat[k] = (1.0
                - spyres_math::exp(model.ln_s[k]) / vals[k])
                * spyres_math::exp(model.ln_e[k]);
            // `extra_heat` is an `auto_diff_real_star_order1`, and its
            // division by a real is `div_self_real`, which multiplies by
            // `powm1(y) = 1/y`
            // (`auto_diff/private/auto_diff_real_star_order1_module.f90:1077-1085`,
            // `math/private/math_pown.f90:64-71`), not a true division.
            model.aux.extra_heat[k] *= 1.0 / (timescale * SECYER);
        }
        Ok(())
    }
}

/// Reads the entropy profile of `do_relax_initial_entropy` for
/// `get_entropy_for_relax_from_eos = ''`
/// (`star/job/run_star_support.f90:2918-3000`): `num_pts` on the first
/// record, then `num_pts` pairs `xq entropy`.
///
/// Fortran list-directed `read(iounit, *)` takes the first value of the first
/// record and drops the rest, reads a value pair from one record and drops
/// extra values, skips blank records and continues onto the next record when
/// a record is short; values are separated by blanks or commas.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the first record is not an
/// integer or the file ends or holds a non-numeric value before `num_pts`
/// pairs are read (`ierr /= 0`, `run_star_support.f90:2924-2930, 2993-3000`).
pub fn parse_entropy_profile_str(
    text: &str,
    fname: &str,
) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    parse_xq_profile_str(text, fname, "2924-2930", "2993-3000")
}

/// Reads the profile of `do_relax_initial_angular_momentum`
/// (`star/job/run_star_support.f90:2857-2884`): `num_pts` on the first
/// record, then `num_pts` pairs `xq angular_momentum`, read as
/// [`parse_entropy_profile_str`] reads its file.
///
/// # Errors
/// As [`parse_entropy_profile_str`] (`run_star_support.f90:2865-2870,
/// 2873-2882`).
pub fn parse_angular_momentum_profile_str(
    text: &str,
    fname: &str,
) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    parse_xq_profile_str(text, fname, "2865-2870", "2873-2882")
}

/// The records of a file read with list-directed `read(iounit, *)`:
/// values separated by blanks or commas, blank records skipped.
pub(crate) struct ListDirectedRecords<'a> {
    records: Box<dyn Iterator<Item = Vec<&'a str>> + 'a>,
}

impl<'a> ListDirectedRecords<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            records: Box::new(
                text.lines()
                    .map(|l| {
                        l.split(|c: char| c.is_whitespace() || c == ',')
                            .filter(|t| !t.is_empty())
                            .collect::<Vec<_>>()
                    })
                    .filter(|toks| !toks.is_empty()),
            ),
        }
    }

    /// One `read(iounit, *)` of `n` values: it starts on a new record,
    /// continues onto the next record while short, and drops the values left
    /// on the last record read. `None` at end of file.
    pub(crate) fn read(&mut self, n: usize) -> Option<Vec<&'a str>> {
        let mut values = Vec::with_capacity(n);
        while values.len() < n {
            values.extend(self.records.next()?);
        }
        values.truncate(n);
        Some(values)
    }
}

/// The list-directed `num_pts` then `(xq, value)` reader shared by the
/// `relax_initial_entropy` and `relax_initial_angular_momentum` files.
/// `file` is the file name as the inlist gives it, written in upstream's
/// failure lines; `first_cite` and `row_cite` are the `run_star_support.f90`
/// lines of the two error branches.
fn parse_xq_profile_str(
    text: &str,
    file: &str,
    first_cite: &str,
    row_cite: &str,
) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    let mut records = ListDirectedRecords::new(text);
    let Some(num_pts) =
        records.read(1).and_then(|first| first[0].parse::<usize>().ok())
    else {
        println!("failed while trying to read 1st line of {file}");
        return Err(StarError::InvalidInput(format!(
            "failed while trying to read 1st line of {file}: num_pts must \
             be an integer (star/job/run_star_support.f90:{first_cite})"
        )));
    };
    let mut xq = Vec::with_capacity(num_pts);
    let mut values = Vec::with_capacity(num_pts);
    for i in 0..num_pts {
        let pair = records.read(2).and_then(|pair| {
            let xq_i = crate::init::zams::parse_fortran_f64(pair[0]).ok()?;
            let v_i = crate::init::zams::parse_fortran_f64(pair[1]).ok()?;
            Some((xq_i, v_i))
        });
        let Some((xq_i, v_i)) = pair else {
            println!("failed while trying to read {file}");
            println!(
                "{}",
                crate::solver::progress::list_text_int(
                    "line",
                    i64::try_from(i + 2).unwrap_or(i64::MAX),
                )
            );
            println!(" perhaps wrong info in 1st line?");
            println!(" 1st line must have num_pts");
            return Err(StarError::InvalidInput(format!(
                "failed while trying to read {file} at line {} \
                 (perhaps wrong info in 1st line; the 1st line must have \
                 num_pts) (star/job/run_star_support.f90:{row_cite})",
                i + 2
            )));
        };
        xq.push(xq_i);
        values.push(v_i);
    }
    Ok((xq, values))
}

/// The entropy profile of `do_relax_initial_entropy` when
/// `get_entropy_for_relax_from_eos` names an EOS
/// (`star/job/run_star_support.f90:2932-3002`): after `num_pts`, each
/// record gives `xq var1 var2`, and the entropy of the cell nearest `xq`
/// comes from the EOS: `eosDT_get` with `(Rho, T) = (var1, var2)`,
/// `eosPT_get` with `(Pgas, T)`, or, for `'eosDE'` and any other value,
/// `eosDT_get_T` solving for `T` at `(Rho, E)`. An unknown value prints
/// upstream's warning and sets `ierr = 1`, which the next read overwrites,
/// so its rows take the `'eosDE'` branch (#534).
///
/// # Errors
/// Returns [`StarError`] on the read failures of
/// [`parse_entropy_profile_str`] (`:2924-2930, 2993-3000`) and when an EOS
/// call fails (`:2961-2991`), after printing upstream's line.
pub fn parse_entropy_profile_with_eos(
    text: &str,
    fname: &str,
    which: &str,
    model: &StarModel,
) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    let mut records = ListDirectedRecords::new(text);
    let Some(num_pts) =
        records.read(1).and_then(|first| first[0].parse::<usize>().ok())
    else {
        println!("failed while trying to read 1st line of {fname}");
        return Err(StarError::InvalidInput(format!(
            "failed while trying to read 1st line of {fname}: num_pts must \
             be an integer (star/job/run_star_support.f90:2924-2930)"
        )));
    };
    if !matches!(which, "eosDT" | "eosPT" | "eosDE") {
        // `:2932-2939`: `write(*,*)` of the `character(len=strlen)` value.
        println!(
            " invalid value for get_entropy_for_relax_from_eos ={which:<256}"
        );
    }
    let ht = crate::micro::micro::builtin_helm_table()?;
    let cfg = &model.eos_config;
    let (nz, species) = (model.nz, model.species);
    let mut xq = Vec::with_capacity(num_pts);
    let mut entropy = Vec::with_capacity(num_pts);
    for i in 0..num_pts {
        // `:2945`: `read(iounit,*,iostat=ierr) xq(i), var1, var2`.
        let row = records.read(3).and_then(|v| {
            let f = |t: &str| crate::init::zams::parse_fortran_f64(t).ok();
            Some((f(v[0])?, f(v[1])?, f(v[2])?))
        });
        let Some((xq_i, var1, var2)) = row else {
            println!("failed while trying to read {fname}");
            println!(
                "{}",
                crate::solver::progress::list_text_int(
                    "line",
                    i64::try_from(i + 2).unwrap_or(i64::MAX),
                )
            );
            println!(" perhaps wrong info in 1st line?");
            println!(" 1st line must have num_pts");
            return Err(StarError::InvalidInput(format!(
                "failed while trying to read {fname} at line {} \
                 (star/job/run_star_support.f90:2993-3000)",
                i + 2
            )));
        };
        // `:2947-2951`: the first k with `1-q(k) <= xq <= 1-q(k+1)`, or
        // `nz` when the loop runs out.
        let k = (0..nz.saturating_sub(1))
            .find(|&k| 1.0 - model.q[k] <= xq_i && 1.0 - model.q[k + 1] >= xq_i)
            .unwrap_or(nz.saturating_sub(1));
        let xa_k = &model.xa[k * species..(k + 1) * species];
        let fail = |what: &str, e: &dyn std::fmt::Display| {
            println!(" failed in {what}");
            StarError::MicrophysicsError(format!(
                "do_relax_initial_entropy: {what} failed at row {}: {e} \
                 (star/job/run_star_support.f90:2953-2991)",
                i + 1
            ))
        };
        let ln_s = match which {
            // `:2953-2962`.
            "eosDT" => {
                spyres_eos::eos_dt_get(ht, var1, var2, &model.chem_id, xa_k, cfg)
                    .map_err(|e| fail("eosDT_get", &e))?
                    .res[spyres_eos::I_LN_S]
            }
            // `:2963-2973`.
            "eosPT" => {
                spyres_eos::eos_pt_get_with_linear(
                    ht,
                    &model.chem_id,
                    xa_k,
                    spyres_math::log10(var1),
                    spyres_math::log10(var2),
                    Some(var1),
                    Some(var2),
                    cfg,
                )
                .map_err(|e| fail("eosPT_get", &e))?
                .eos
                .res[spyres_eos::I_LN_S]
            }
            // `:2974-2991`, with `logT_tol = logE_tol = 1d-8` and
            // `MAX_ITERS = 20` (`:2910-2911`).
            _ => {
                let t_guess_gas =
                    2.0 * var2 * model.abar[k] * spyres_const::MP
                        / (3.0 * spyres_const::KERG * (1.0 + model.zbar[k]));
                let t_guess_rad =
                    spyres_math::pow(var2 / spyres_const::CRAD, 0.25);
                // `run_star_support.o:0x24c6`: `minsd T_guess_gas,
                // T_guess_rad`.
                let log_t_guess =
                    spyres_math::log10(f_min_mesa(t_guess_rad, t_guess_gas));
                spyres_eos::eos_dt_get_t(
                    ht,
                    &model.chem_id,
                    xa_k,
                    spyres_math::log10(var1),
                    spyres_eos::I_LN_E as isize,
                    spyres_math::log10(var2) * spyres_const::LN10,
                    log_t_guess,
                    1.0e-8,
                    1.0e-8 * spyres_const::LN10,
                    20,
                    cfg,
                )
                .map_err(|e| fail("eosDT_get_T (as eosDE)", &e))?
                .eos
                .res[spyres_eos::I_LN_S]
            }
        };
        xq.push(xq_i);
        entropy.push(spyres_math::exp(ln_s));
    }
    Ok((xq, entropy))
}

/// `before_evolve_relax_entropy`, `relax_entropy_adjust_model` and
/// `relax_entropy_check_model` (`star/private/relax.f90:811-917`).
struct RelaxEntropy {
    target: RelaxEntropyTarget,
    /// `ipar(2)`: `max_steps_to_use + model_number + 1` at the start.
    max_model_number: usize,
}

impl RelaxHooks for RelaxEntropy {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        setup_before_relax(model);
        Ok(())
    }

    fn check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<RelaxHookResult, StarError> {
        // `do_bare_bones_check_model` only gathers history values.
        // `adjust_entropy` (`relax.f90:887-915`) interpolates the target
        // onto the cells; its average relative error is only printed
        // (`relax.f90:866-868`), which `SPYRES` does not write
        // (`#147`). A failed interpolation sets `terminate`, which
        // the two checks below overwrite when they apply.
        let mut result = RelaxHookResult::KeepGoing;
        if self.target.at_cell_centers(model).is_err() {
            result =
                RelaxHookResult::Terminate(String::from(ENTROPY_INTERP_FAILED));
        }
        let job = &model.job;
        if model.star_age
            >= job.timescale_for_relax_entropy
                * job.num_timescales_for_relax_entropy
            || model.model_number >= self.max_model_number
        {
            result =
                RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY));
        }
        Ok(result)
    }
}

/// `do_relax_entropy` (`star/private/relax.f90:694-809`): relaxes the
/// entropy of `model` toward `target` for at most `max_steps_to_use` steps
/// or until `star_age` reaches `timescale_for_relax_entropy *
/// num_timescales_for_relax_entropy` years, with composition change by
/// burning, mixing and element diffusion off and the timestep limited to
/// `max_dt_for_relax_entropy` years. The controls, the clock and
/// `other_energy` are restored afterwards.
///
/// # Errors
/// Returns [`StarError`] when the relax fails.
pub(crate) fn do_relax_entropy(
    model: &mut StarModel,
    max_steps_to_use: usize,
    target: RelaxEntropyTarget,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let tap = crate::io::phase_tap::RelaxScope::enter("entropy", model);
    let max_model_number = model.controls.max_model_number;
    let new_max_model_number = max_steps_to_use + model.model_number + 1;
    model.with_internal_controls_diff(
        "relax_entropy:max_model_number",
        "star/private/relax.f90:728",
        |c| c.max_model_number = Some(new_max_model_number),
    );
    // `star/private/relax.f90:728`.
    let line = spyres_utils::fortran_write::write_list_directed(
        &[
            spyres_utils::fortran_format::FortranValue::Str(
                "relax_entropy: max_steps_to_use",
            ),
            spyres_utils::fortran_format::FortranValue::Int(
                i64::try_from(max_steps_to_use).unwrap_or(i64::MAX),
            ),
        ],
        false,
    )
    .map_err(StarError::InvalidInput)?;
    println!("{line}");

    let dxdt_nuc_factor = model.controls.dxdt_nuc_factor;
    let mix_factor = model.controls.mix_factor;
    let do_element_diffusion = model.controls.do_element_diffusion;
    let starting_dt_next = model.dt_next;
    let max_years_for_timestep = model.controls.max_years_for_timestep;
    let max_dt = model.job.max_dt_for_relax_entropy;
    let use_other_energy = model.controls.use_other_energy;
    model.with_internal_controls_diff(
        "relax_entropy:set_controls",
        "star/private/relax.f90:740-762",
        |c| {
            c.dxdt_nuc_factor = 0.0;
            c.mix_factor = 0.0;
            c.do_element_diffusion = false;
            c.max_years_for_timestep = max_dt;
            c.use_other_energy = true;
        },
    );
    // `star/make/relax.o:0x11a65`: `minsd %xmm2[dt_next], %xmm0[max_dt*secyer]`.
    model.dt_next = f_min_mesa(max_dt * SECYER, model.dt_next);
    // `s% other_energy => entropy_relax_other_energy`
    // (`relax.f90:761`), applied by `apply_extra_heat_controls`.
    let other_energy = model.aux.relax_entropy.replace(target.clone());
    // `time = s% time; s% time = 0d0` (`relax.f90:762-763`): `star_age`
    // follows from `time` at each step, so the relax ends on the age reached
    // since this point (`relax.f90:870`).
    let time = model.time_sec;
    model.time_sec = 0.0;

    let mut hooks = RelaxEntropy {
        target,
        max_model_number: new_max_model_number,
    };
    let res = do_internal_evolve(model, &mut hooks, true, extras);

    model.dt_next = starting_dt_next;
    model.with_internal_controls_diff(
        "relax_entropy:restore_controls",
        "star/private/relax.f90:770-778",
        |c| {
            c.max_model_number = max_model_number;
            c.dxdt_nuc_factor = dxdt_nuc_factor;
            c.mix_factor = mix_factor;
            c.do_element_diffusion = do_element_diffusion;
            c.max_years_for_timestep = max_years_for_timestep;
            c.use_other_energy = use_other_energy;
        },
    );
    model.aux.relax_entropy = other_energy;
    // `s% time = time` (`relax.f90:778`); `do_internal_evolve` has already
    // put back the `star_age` it saved on entry (`restore_stuff`,
    // `relax.f90:4245`).
    model.time_sec = time;
    if res.is_ok() {
        tap.exit(model);
    }
    res
}

#[cfg(test)]
#[path = "../unit_tests/inline/init_relax_entropy.rs"]
mod tests;
