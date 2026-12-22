// SPDX-License-Identifier: GPL-3.0-or-later
//! Parallel thread-local nuclear reaction network evaluation (`do_net`)
//! corresponding to `star/private/net.f90:62-436` and
//! `star/job/run_star_support.f90:1493-1524`.

use rayon::prelude::*;
use spyres_chem::{NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{LN10, PI4, QCONV};
use spyres_eos::I_ETA;
use spyres_math::exp10;
use spyres_math::Quad;
use spyres_net::derivs::{eval_net_with_work, with_thread_local_work};
use spyres_net::types::NUM_RVS;
use spyres_net::{NetError, NetGeneralInfo, NetWorkOutputs};
use spyres_utils::is_bad;

use crate::controls::{StarError, StarJobControls};
use crate::state::model::StarModel;

/// Builds the 0-based `rate_factors` vector (`len = net_info.num_reactions`)
/// from `&star_job` special rate factor controls (`run_star_support.f90:1493-1524`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a requested reaction name is absent
/// from the active network (unless a `change_net` transition to a different
/// network is still pending).
pub fn build_rate_factors(
    job: &StarJobControls,
    net_info: &NetGeneralInfo,
) -> Result<Vec<f64>, StarError> {
    let mut factors = vec![1.0_f64; net_info.num_reactions];
    if job.num_special_rate_factors == 0 {
        return Ok(factors);
    }
    // `(change_initial_net .or. change_net) .and. new_net_name /= net_name`
    // (`star/job/run_star_support.f90:1497-1498`).
    if (job.change_initial_net || job.change_net)
        && job.new_net_name.trim_end() != job.net_name.trim_end()
    {
        return Ok(factors);
    }
    for i in 0..job.num_special_rate_factors {
        let name = job
            .reaction_for_special_factor
            .get(i)
            .map_or("", |s| s.trim());
        if name.is_empty() {
            continue;
        }
        let Some(idx1) = net_info.reaction_index_by_name(name) else {
            return Err(StarError::InvalidInput(format!(
                "reaction_for_special_factor({}) = '{name}' not found in active network '{}'",
                i + 1,
                job.net_name
            )));
        };
        let fac = job.special_rate_factor.get(i).copied().unwrap_or(1.0);
        factors[idx1 - 1] = fac;
    }
    Ok(factors)
}

/// `set_rate_factors` (`star/job/run_star_support.f90:1476-1527`), which
/// `set_net` calls twice, once inside `net_tables` (`star/private/net.f90:729`)
/// and once after `set_chem_names` (`:670`). It stores the factors for the
/// star's current net definition, so later net evaluations read them as
/// upstream reads `s% rate_factors`, and writes the `set special rate factor
/// for` lines (list-directed, `:1520-1522`). A reaction absent from the net
/// prints `Failed to find reaction_for_special_factor` (`:1513-1515`), and
/// after the loop `mesa_error` stops the run (`:1525`).
///
/// # Errors
/// [`StarError::InvalidInput`] when a named reaction is not in the net.
pub fn set_rate_factors(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
) -> Result<(), StarError> {
    // `s% rate_factors(:) = 1` (`:1493`).
    let mut factors = vec![1.0_f64; net_info.num_reactions];
    let job = &model.job;
    let skip = job.num_special_rate_factors == 0
        || ((job.change_initial_net || job.change_net)
            && job.new_net_name.trim_end() != job.net_name.trim_end());
    let mut missing = Vec::new();
    if !skip {
        for i in 0..job.num_special_rate_factors {
            let name = job
                .reaction_for_special_factor
                .get(i)
                .map_or("", |s| s.trim());
            if name.is_empty() {
                continue;
            }
            let fac = job.special_rate_factor.get(i).copied().unwrap_or(1.0);
            // `j = net_reaction_ptr(rates_reaction_id(name))`, `0` when the
            // reaction is unknown or not in the net (`:1509-1511`).
            let j = net_info.reaction_index_by_name(name).unwrap_or(0);
            let line = |text: &str| {
                format!(
                    "{}{}",
                    crate::solver::progress::list_text_int(
                        &format!("{text}{name}"),
                        i64::try_from(j).unwrap_or(i64::MAX),
                    ),
                    spyres_mtx::fortran_io::list_directed_real(fac)
                )
            };
            if j == 0 {
                println!(
                    "{}",
                    line("Failed to find reaction_for_special_factor ")
                );
                missing.push(name.to_string());
                continue;
            }
            factors[j - 1] = fac;
            println!("{}", line("set special rate factor for "));
        }
    }
    model.aux.rate_factors = Some((model.net_definition, factors));
    if missing.is_empty() {
        Ok(())
    } else {
        // `if (error) call mesa_error(__FILE__,__LINE__)` (`:1525`).
        Err(StarError::InvalidInput(format!(
            "reaction_for_special_factor not found in active network '{}': {} \
             (star/job/run_star_support.f90:1512-1518,1525)",
            model.job.net_name,
            missing.join(", ")
        )))
    }
}

/// Invokes `extras.set_rate_factors` at the first upstream `set_net` call site
/// inside `net_tables` (`star/private/net.f90:729-733, 619-622`), before
/// updating `species`/`chem_id`/`iso_names`/`layout` or checking `h1`/`he4`.
///
/// # Errors
/// Propagates [`StarError`] from `extras.set_rate_factors`.
pub(crate) fn call_set_rate_factors_in_net_tables(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    if let Err(e) = extras.set_rate_factors(model, net_info) {
        if model.controls.output.report_ierr {
            println!(" failed in set_rate_factors");
        }
        println!(" set_net failed in net_tables");
        return Err(e);
    }
    Ok(())
}

/// Invokes `extras.set_rate_factors` at the second upstream `set_net` call site
/// after `set_chem_names` (`star/private/net.f90:670-674`).
///
/// # Errors
/// Propagates [`StarError`] from `extras.set_rate_factors`.
pub(crate) fn call_set_rate_factors_after_chem_names(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    if let Err(e) = extras.set_rate_factors(model, net_info) {
        println!(" set_net failed in s% set_rate_factors");
        return Err(e);
    }
    Ok(())
}

/// The `s% rate_factors` that [`set_rate_factors`] stored for the star's
/// current net definition. A star made without a `set_net` (direct library
/// use) has none stored; its factors are built from the same `&star_job`
/// controls by [`build_rate_factors`].
///
/// # Errors
/// Propagates [`build_rate_factors`] errors.
pub fn current_rate_factors(
    model: &StarModel,
    net_info: &NetGeneralInfo,
) -> Result<Vec<f64>, StarError> {
    match &model.aux.rate_factors {
        Some((def, f)) if *def == model.net_definition => Ok(f.clone()),
        _ => build_rate_factors(&model.job, net_info),
    }
}

pub(crate) fn scale_eps_nuc_categories(
    raw_cats: &[f64; NUM_CATEGORIES],
    eps_val: f64,
    eps_fac: f64,
    cats_already_cgs: bool,
) -> [f64; NUM_CATEGORIES] {
    let mut cats = [0.0_f64; NUM_CATEGORIES];
    let mut eps_cat_sum = 0.0_f64;
    for (dst, &src) in cats.iter_mut().zip(raw_cats.iter()) {
        let c_val = if cats_already_cgs { src } else { QCONV * src };
        *dst = c_val;
        eps_cat_sum += c_val;
    }
    let alfa = if eps_cat_sum.abs() < 1.0e-10 {
        1.0
    } else {
        eps_val / eps_cat_sum
    };
    // `star/private/net.f90:327,366-372`: renormalize by `alfa` first, then
    // scale by `eps_nuc_factor` when `!= 1`.
    for c_val in &mut cats {
        *c_val *= alfa;
    }
    if eps_fac != 1.0 {
        for c_val in &mut cats {
            *c_val *= eps_fac;
        }
    }
    cats
}

/// Evaluates `do1_net(..., do_jac = .false.)` on a single zone to populate
/// post-burn `eps_nuc_categories` (`star/private/struct_burn_mix.f90:1112` and
/// `star/private/net.f90:180-372`, passing `just_dxdt = .false.` at
/// `net.f90:234,246`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_zone_eps_nuc_categories(
    net_info: &NetGeneralInfo,
    zone: usize,
    xa_k: &[f64],
    t_in: f64,
    log_t_in: f64,
    rho_k: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnd: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening: spyres_rates::Screening<'_>,
    use_3a_fl87: bool,
    use_suzuki: bool,
    max_logt: f64,
    max_abar: f64,
    eps_fac: f64,
    dxdt_fac: f64,
    max_abs_eps_nuc: f64,
) -> Result<[f64; NUM_CATEGORIES], StarError> {
    if (eps_fac == 0.0 && dxdt_fac == 0.0) || abar > max_abar {
        return Ok([0.0; NUM_CATEGORIES]);
    }
    let species = xa_k.len();
    let mut t_k = t_in;
    let mut log_t = log_t_in;
    if max_logt > 0.0 && log_t > max_logt {
        log_t = max_logt;
        t_k = exp10(log_t);
    }
    let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 128];
    let mut heap_dydt = Vec::new();
    let dydt: &mut [[Quad; NUM_RVS]] = if species <= 128 {
        &mut stack_dydt[..species]
    } else {
        heap_dydt.resize(species, [Quad::ZERO; NUM_RVS]);
        &mut heap_dydt[..]
    };
    with_thread_local_work(net_info, |w| {
        // Upstream `do1_net` calls `net_get` with `just_dxdt = .false.`
        // (`star/private/net.f90:234,246`); `true` skips `eps_nuc_categories`
        // accumulation in paired REACLIB reactions (Refs #626).
        let (raw_eps, _, _, _) = eval_net_with_work(
            net_info,
            w,
            dydt,
            false,
            xa_k,
            t_k,
            log_t,
            rho_k,
            log_rho,
            abar,
            zbar,
            z2bar,
            ye,
            eta,
            d_eta_dlnt,
            d_eta_dlnd,
            rate_factors,
            weak_rate_factor,
            screening,
            use_3a_fl87,
            use_suzuki,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "do_net failed at zone {zone}: {e}"
            ))
        })?;
        if is_bad(raw_eps) {
            return Err(StarError::MicrophysicsError(format!(
                "do1_net: non-finite eps_nuc ({raw_eps}) at zone {zone}"
            )));
        }
        let eps_val = if raw_eps.abs() > max_abs_eps_nuc {
            max_abs_eps_nuc.copysign(raw_eps)
        } else {
            raw_eps
        };
        let (raw_cats, direct) = match w.outputs() {
            NetWorkOutputs::DirectCgs {
                eps_nuc_categories, ..
            } => (eps_nuc_categories, true),
            NetWorkOutputs::Molar {
                eps_nuc_categories_mev,
                ..
            } => (eps_nuc_categories_mev, false),
        };
        Ok(scale_eps_nuc_categories(raw_cats, eps_val, eps_fac, direct))
    })
}

/// Whether the rates module's `warn_rates_for_high_temp` is on for the next
/// evaluation: the control's value, set by `rates_warning_init`
/// (`star/job/run_star_support.f90:1549-1550`), except during the solver
/// iterations, when `newt` turns it off (`star/private/struct_burn_mix.f90:789-796`).
#[must_use]
pub fn rates_warning_active(model: &StarModel) -> bool {
    model.controls.output.warn_rates_for_high_temp
        && !model.aux.doing_solver_iterations
}

/// Sets the rates module's process-wide `warn_rates_for_high_temp` to
/// [`rates_warning_active`] before a network evaluation. The warning itself is
/// written once per rate evaluation at or above `max_safe_logT_for_rates`
/// (`rates/private/rates_support.f90:90-93`), by
/// `spyres_net::rate_cache::eval_raw_rates_with_grid`.
pub(crate) fn sync_rates_warning(model: &StarModel) {
    spyres_net::rate_cache::set_warn_rates_for_high_temp(rates_warning_active(
        model,
    ));
}

/// Evaluates the nuclear reaction network across all `nz` zones in parallel
/// using thread-local `NetWorkState` workspaces (`do_net` in
/// `star/private/net.f90:62-436`).
///
/// Zones handled by operator-split 1-zone burning during `do_struct_burn_mix`
/// (`doing_struct_burn_mix && op_split_burn && T_start[k] >= op_split_burn_min_T`,
/// `star/private/net.f90:160-164`) are left untouched so `burn_avg_epsnuc` and post-burn
/// categories remain intact across Newton iterations.
///
/// # Errors
/// Returns [`StarError`] if `rate_factors` lookup or reaction evaluation fails.
pub fn do_net(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
) -> Result<(), StarError> {
    sync_rates_warning(model);
    let report = model.controls.output.report_ierr;
    let res = do_net_inner(model, net_info, skip_jacobian);
    crate::controls::output::report_result_ierr(report, res)
}

/// Internal variant of [`do_net`] that also captures unmultiplied
/// $(\partial \dot{X}_j / \partial \rho, \partial \dot{X}_j / \partial T)$
/// (already scaled by `dxdt_nuc_factor` and `clipped_t` matching upstream
/// `s% d_dxdt_nuc_drho` / `s% d_dxdt_nuc_dT`) when `raw` is `Some`.
pub(crate) fn do_net_with_raw(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
    raw: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
) -> Result<(), StarError> {
    sync_rates_warning(model);
    let report = model.controls.output.report_ierr;
    let res = do_net_inner_with_raw(model, net_info, skip_jacobian, raw);
    crate::controls::output::report_result_ierr(report, res)
}

/// `screening_option` (`rates/public/rates_lib.f90:623-646`) without its
/// `rates_other_screening` branch: `StrLowCase` of the name in a
/// `character(len=64)` variable (ASCII letters only; leading blanks kept,
/// trailing blanks ignored by the comparison), then `'no_screening'` or a
/// blank name, `'extended'`, `'salpeter'` or `'chugunov'`. `None` is
/// upstream's `ierr = -1`.
#[must_use]
pub fn screening_option(name: &str) -> Option<spyres_rates::ScreeningMode> {
    use spyres_rates::ScreeningMode;
    let option: String = name
        .chars()
        .take(64)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match option.trim_end_matches(' ') {
        "no_screening" | "" => Some(ScreeningMode::NoScreening),
        "extended" => Some(ScreeningMode::Extended),
        "salpeter" => Some(ScreeningMode::Salpeter),
        "chugunov" => Some(ScreeningMode::Chugunov),
        _ => None,
    }
}

/// `get_screening_mode` (`star/private/net.f90:562-575`) when it fails:
/// the trimmed `s% screening_mode` when it names no mode and no
/// `other_screening` routine is installed (`screening_option` then returns
/// `other_screening` whatever the name, `rates/public/rates_lib.f90:632-633`).
#[must_use]
pub fn unknown_screening_mode(model: &StarModel) -> Option<&str> {
    let other = model.controls.use_other_screening
        && model.aux.other_screening.is_some();
    if other || screening_option(&model.controls.screening_mode_name).is_some()
    {
        return None;
    }
    Some(model.controls.screening_mode_name.trim_end_matches(' '))
}

/// `show_stuff` (`star/private/net.f90:422-558`) up to its first statement
/// with no defined result. A rate factor other than 1 is written with
/// format `2`, whose `i12` cannot take a real (`:452-457`; gfortran stops
/// with a runtime error); with every factor 1, the two blank lines
/// (`:461, 463`) are written and the sort reads `rate_raw`, a local pointer
/// that is never associated (`:437, 466`). Either way there is nothing to
/// reproduce (#1701).
fn show_stuff(rate_factors: &[f64]) -> StarError {
    if rate_factors.iter().any(|&f| f != 1.0) {
        return StarError::InvalidInput(String::from(
            "show_stuff: write(*,2) of a real rate factor under format 2 \
             (a55,i12,...): gfortran runtime error 'Expected INTEGER for \
             item 2 in formatted transfer, got REAL' \
             (star/private/net.f90:452-457; #1701)",
        ));
    }
    println!();
    println!();
    StarError::InvalidInput(String::from(
        "show_stuff reads rate_raw, a pointer that is never associated \
         (star/private/net.f90:437, 466): no defined value (#1701)",
    ))
}

/// Evaluates reaction network rates and composition derivatives across all zones
/// (`do_net` / `do1_net` in `star/private/net.f90:39-436`).
///
/// # Errors
/// Returns [`StarError`] if rate-factor lookup or network evaluation fails.
pub fn do_net_inner(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
) -> Result<(), StarError> {
    do_net_inner_with_raw(model, net_info, skip_jacobian, None)
}

fn do_net_inner_with_raw(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
    raw: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
) -> Result<(), StarError> {
    // `start_time` / `update_time(..., s% time_nonburn_net)` (`star/private/net.f90:103, 125`).
    let timing_start = model.aux.timing.start_time();
    let timed =
        do_net_inner_with_raw_timed_body(model, net_info, skip_jacobian, raw);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::NonburnNet,
    );
    timed
}

/// The body of [`do_net_inner_with_raw`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn do_net_inner_with_raw_timed_body(
    model: &mut StarModel,
    net_info: &NetGeneralInfo,
    skip_jacobian: bool,
    mut raw: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0 || species == 0 {
        return Ok(());
    }
    if let Some((ref mut raw_drho, ref mut raw_dt)) = raw {
        if skip_jacobian {
            raw_drho.clear();
            raw_dt.clear();
        } else {
            raw_drho.resize(nz * species, 0.0);
            raw_drho.fill(0.0);
            raw_dt.resize(nz * species, 0.0);
            raw_dt.fill(0.0);
        }
    }
    if model.aux.eps_nuc_categories.len() != nz {
        model
            .aux
            .eps_nuc_categories
            .resize(nz, [0.0; NUM_CATEGORIES]);
    }

    let max_logt = model.controls.max_logt_for_net;
    let max_abar = model.controls.max_abar_for_burning;
    let eps_fac = model.controls.eps_nuc_factor;
    let dxdt_fac = model.controls.dxdt_nuc_factor;
    if eps_fac == 0.0 && dxdt_fac == 0.0 {
        // `star/private/net.f90:59-77`: zero all zones (including
        // `burn_avg_epsnuc` and `burn_num_iters` when `op_split_burn`) and
        // return early.
        model.eps_nuc[..nz].fill(0.0);
        model.d_epsnuc_dlnd[..nz].fill(0.0);
        model.d_epsnuc_dlnt[..nz].fill(0.0);
        model.d_epsnuc_dx[..nz * species].fill(0.0);
        model.aux.eps_nuc_categories[..nz].fill([0.0; NUM_CATEGORIES]);
        model.dxdt_nuc[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dlnd[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dlnt[..nz * species].fill(0.0);
        model.d_dxdt_nuc_dx[..nz * species * species].fill(0.0);
        model.eps_nuc_neu_total[..nz].fill(0.0);
        if model.controls.op_split_burn {
            if model.aux.burn_avg_epsnuc.len() >= nz {
                model.aux.burn_avg_epsnuc[..nz].fill(0.0);
            }
            if model.aux.burn_num_iters.len() >= nz {
                model.aux.burn_num_iters[..nz].fill(0);
            }
        }
        return Ok(());
    }

    // `star/private/net.f90:84-91`: `use_other_net_derivs` fails with an
    // `approx` net. Otherwise `net_other_net_derivs => s% other_net_derivs`,
    // which `init.f90` leaves unassociated, so `net/private/net_derivs.f90:204`
    // calls nothing.
    if model.controls.misc.use_other_net_derivs
        && model.job.net_name.contains("approx")
    {
        return Err(StarError::InvalidInput(String::from(
            "use_other_net_derivs does not work with approx nets \
             (star/private/net.f90:86-90)",
        )));
    }
    // `use_other_net_get` calls `s% other_net_get` (`net.f90:231-244`), whose
    // default `null_other_net_get` calls `net_get` with the same arguments
    // (`star/other/other_net_get.f90:30-86`, `star/private/init.f90:628`).
    let other_net_get = if model.controls.misc.use_other_net_get {
        model.aux.other_net_get.clone()
    } else {
        None
    };
    let other_net_derivs = if model.controls.misc.use_other_net_derivs {
        model.aux.other_net_derivs.clone()
    } else {
        None
    };

    let rate_factors = current_rate_factors(model, net_info)?;
    let use_3a_fl87 = model.job.use_3a_fl87;
    let use_suzuki = model.job.use_suzuki_weak_rates;
    let weak_rate_factor = model.controls.weak_rate_factor;
    let max_abs_eps_nuc = model.controls.max_abs_eps_nuc;
    let nonlocal_nico_kap_gamma = model.controls.nonlocal_nico_kap_gamma;
    let nonlocal_nico_decay_heat = model.controls.nonlocal_nico_decay_heat;
    let other_screening = crate::micro::other_hooks::other_screening_for(model);
    let screening = crate::micro::other_hooks::screening(
        model.controls.screening_mode,
        other_screening.as_ref(),
    );
    let doing_split =
        model.aux.doing_struct_burn_mix && model.controls.op_split_burn;
    let split_min_t = model.controls.op_split_burn_min_t;
    let stop_for_bad_nums = model.controls.stop_for_bad_nums;
    let report_ierr = model.controls.output.report_ierr;
    let unknown_screening = unknown_screening_mode(model).map(String::from);
    // `star/private/net.f90:212-225`: with `solver_test_net_partials`, every
    // cell that reaches `net_get` sets `s% solver_test_partials_var` and
    // `s% solver_test_partials_dx_sink` (the same for every cell) and
    // `net_test_partials_i`; the self-test cell is evaluated per call here
    // (#1713).
    let test_net = model.controls.solver_test_net_partials;
    let (test_var, test_dx_sink, test_i) = if test_net {
        let (vars, _) =
            crate::state::star_utils_ext::model_var_and_equ_names(model);
        let nvar_hydro = vars.len() as i64 - species as i64;
        let look = |name: &str| -> i64 {
            let name = name.trim_end();
            vars.iter()
                .position(|n| n.trim_end() == name)
                .map_or(0, |i| i as i64 + 1)
        };
        let i_var = look(&model.controls.solver_test_partials_var_name);
        let i_var_sink = look(&model.controls.solver_test_partials_sink_name);
        let dx_sink = if i_var > nvar_hydro {
            i_var_sink - nvar_hydro
        } else {
            0
        };
        (i_var, dx_sink, i_var - nvar_hydro)
    } else {
        (0, 0, 0)
    };
    let test_k0 = (0..nz).find(|&k| {
        test_net
            && crate::solver::test_partials::is_test_partials_cell(model, k)
    });
    let test_reached = std::sync::atomic::AtomicBool::new(false);
    let test_value: std::sync::Mutex<Option<Result<(f64, f64), String>>> =
        std::sync::Mutex::new(None);

    let catalog = NuclideCatalog::builtin_ref();
    let aion: Vec<f64> = net_info
        .chem_id
        .iter()
        .map(|&cid| catalog.get_by_id(cid).map_or(1.0, |n| n.z_plus_n as f64))
        .collect();

    let t_slice = &model.t;
    let lnt_slice = &model.ln_t;
    let rho_slice = &model.rho;
    let lnd_slice = &model.lnd;
    let lnt_start_slice = &model.ln_t_start;
    let dm_slice = &model.dm;
    let rmid_slice = &model.rmid;
    let xa_slice = &model.xa;
    let abar_slice = &model.abar;
    let zbar_slice = &model.zbar;
    let z2bar_slice = &model.z2bar;
    let ye_slice = &model.ye;
    let eta_slice = &model.eta;
    let eos_dlnt_slice = &model.eos_d_dlnt;
    let eos_dlnd_slice = &model.eos_d_dlnd;

    let eps_nuc = &mut model.eps_nuc[..nz];
    let d_eps_dlnd = &mut model.d_epsnuc_dlnd[..nz];
    let d_eps_dlnt = &mut model.d_epsnuc_dlnt[..nz];
    let eps_neu = &mut model.eps_nuc_neu_total[..nz];
    let eps_cats = &mut model.aux.eps_nuc_categories[..nz];
    let d_eps_dx = &mut model.d_epsnuc_dx[..nz * species];
    let dxdt_nuc = &mut model.dxdt_nuc[..nz * species];
    let d_dxdt_dlnd = &mut model.d_dxdt_nuc_dlnd[..nz * species];
    let d_dxdt_dlnt = &mut model.d_dxdt_nuc_dlnt[..nz * species];
    let d_dxdt_dx = &mut model.d_dxdt_nuc_dx[..nz * species * species];
    let nr = net_info.num_reactions;
    model.zone_rates.ensure(nz, nr);
    let rate_stride = model.zone_rates.stride();
    let zone_rates = &mut model.zone_rates.data[..nz * rate_stride];

    // `star/private/net.f90:105-120`: one `do1_net` per cell.
    #[allow(clippy::too_many_arguments)]
    let cell = |k: usize,
                eps_k: &mut f64,
                deps_d_k: &mut f64,
                deps_t_k: &mut f64,
                neu_k: &mut f64,
                cats_k: &mut [f64; NUM_CATEGORIES],
                deps_x_k: &mut [f64],
                dxdt_k: &mut [f64],
                ddxdt_d_k: &mut [f64],
                ddxdt_t_k: &mut [f64],
                ddxdt_x_k: &mut [f64],
                raw_drho_k: &mut [f64],
                raw_dt_k: &mut [f64],
                rates_k: &mut [f64]|
     -> Result<(), StarError> {
        if doing_split {
            let t_start_k = lnt_start_slice
                .get(k)
                .copied()
                .map_or(t_slice[k], spyres_math::exp);
            if t_start_k >= split_min_t {
                return Ok(());
            }
        }

        if abar_slice[k] > max_abar {
            *eps_k = 0.0;
            *deps_d_k = 0.0;
            *deps_t_k = 0.0;
            *neu_k = 0.0;
            cats_k.fill(0.0);
            deps_x_k.fill(0.0);
            dxdt_k.fill(0.0);
            ddxdt_d_k.fill(0.0);
            ddxdt_t_k.fill(0.0);
            ddxdt_x_k.fill(0.0);
            return Ok(());
        }

        // `get_screening_mode` fails: write and `mesa_error`
        // (`star/private/net.f90:195-200`).
        if let Some(name) = &unknown_screening {
            println!(" unknown string for screening_mode: {name}");
            return Err(StarError::InvalidInput(format!(
                "mesa_error in do1_net: unknown string for screening_mode: \
                 {name} (star/private/net.f90:195-200)"
            )));
        }

        // `star/private/net.f90:185-193`: `log10_rho = lnd/ln10`,
        // `log10_T = lnT/ln10`, with `max_logT_for_net` clipping.
        let mut t_k = t_slice[k];
        let mut log_t = lnt_slice[k] / LN10;
        let clipped_t = max_logt > 0.0 && log_t > max_logt;
        if clipped_t {
            log_t = max_logt;
            t_k = exp10(log_t);
        }

        let rho_k = rho_slice[k];
        let log_rho = lnd_slice[k] / LN10;
        let xa_k = &xa_slice[k * species..(k + 1) * species];
        if test_net {
            test_reached.store(true, std::sync::atomic::Ordering::Relaxed);
        }

        let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 128];
        let mut heap_dydt = Vec::new();
        let dydt: &mut [[Quad; NUM_RVS]] = if species <= 128 {
            &mut stack_dydt[..species]
        } else {
            heap_dydt.resize(species, [Quad::ZERO; NUM_RVS]);
            &mut heap_dydt[..]
        };

        with_thread_local_work(net_info, |w| {
            // `star/private/net.f90:245-246`: `do1_net` always passes
            // `just_dxdt = .false.` into `net_get` so `eps_nuc` and
            // `eps_nuc_categories` accumulate on general nets even when
            // `skip_jacobian` zeroes Jacobian outputs below (`#1020`).
            let (raw_eps, raw_deps_dt, raw_deps_drho, raw_neu) =
                if let Some(hook) = &other_net_get {
                    let args = crate::micro::other_hooks::OtherNetGetArgs {
                        k,
                        g: net_info,
                        just_dxdt: false,
                        xa: xa_k,
                        temp: t_k,
                        log10_temp: log_t,
                        rho: rho_k,
                        log10_rho: log_rho,
                        abar: abar_slice[k],
                        zbar: zbar_slice[k],
                        z2bar: z2bar_slice[k],
                        ye: ye_slice[k],
                        eta: eta_slice[k],
                        d_eta_dlnt: eos_dlnt_slice[k][I_ETA],
                        d_eta_dlnrho: eos_dlnd_slice[k][I_ETA],
                        rate_factors: &rate_factors,
                        weak_rate_factor,
                        screening,
                        use_3a_fl87,
                        use_suzuki,
                    };
                    hook.0.call(&args, w, dydt)
                } else if let Some(derivs_hook) = &other_net_derivs {
                    spyres_net::eval_net_with_work_and_qs_and_hook(
                        net_info,
                        w,
                        dydt,
                        false,
                        xa_k,
                        t_k,
                        log_t,
                        rho_k,
                        log_rho,
                        abar_slice[k],
                        zbar_slice[k],
                        z2bar_slice[k],
                        ye_slice[k],
                        eta_slice[k],
                        eos_dlnt_slice[k][I_ETA],
                        eos_dlnd_slice[k][I_ETA],
                        &rate_factors,
                        weak_rate_factor,
                        &[],
                        &[],
                        screening,
                        use_3a_fl87,
                        use_suzuki,
                        Some(derivs_hook.0.as_ref()),
                    )
                    .map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "do_net failed at zone {k}: {e} (upstream \
                             continues past the failure, \
                             star/private/net.f90:266, 799; #1700)"
                        ))
                    })
                } else {
                    eval_net_with_work(
                        net_info,
                        w,
                        dydt,
                        false,
                        xa_k,
                        t_k,
                        log_t,
                        rho_k,
                        log_rho,
                        abar_slice[k],
                        zbar_slice[k],
                        z2bar_slice[k],
                        ye_slice[k],
                        eta_slice[k],
                        eos_dlnt_slice[k][I_ETA],
                        eos_dlnd_slice[k][I_ETA],
                        &rate_factors,
                        weak_rate_factor,
                        screening,
                        use_3a_fl87,
                        use_suzuki,
                    )
                    .map_err(|e| {
                        // `save_rates` resets `ierr = 0` (`star/private/
                        // net.f90:799`), so upstream carries on past a failed
                        // `net_get` with the outputs it left, which have no
                        // defined value; the `ierr /= 0` report at `:336-347`
                        // is reached only if `get_net_ptr` fails (#1700).
                        StarError::MicrophysicsError(format!(
                            "do_net failed at zone {k}: {e} (upstream \
                             continues past the failure, \
                             star/private/net.f90:266, 799; #1700)"
                        ))
                    })
                }?;
            // `just_dxdt = .false.` above, so both derivatives are set
            // (`None` only after an approx21 `just_dxdt` call, #1993).
            let (Some(raw_deps_dt), Some(raw_deps_drho)) =
                (raw_deps_dt, raw_deps_drho)
            else {
                return Err(StarError::MicrophysicsError(
                    NetError::unset_after_just_dxdt("d_eps_nuc_dT").to_string(),
                ));
            };

            if test_k0 == Some(k) {
                // `net_test_partials` in `net_get`
                // (`net/private/net_eval.f90:222-230, 291-299`).
                let v = if net_info.doing_approx21 {
                    let d = match w.outputs() {
                        NetWorkOutputs::DirectCgs { d_eps_nuc_dx, .. } => {
                            usize::try_from(test_i)
                                .ok()
                                .filter(|&i| i >= 1 && i <= species)
                                .and_then(|i| d_eps_nuc_dx.map(|d| d[i - 1]))
                        }
                        NetWorkOutputs::Molar { .. } => None,
                    };
                    if net_info.add_co56_to_approx21 {
                        println!(" net: eval_net_approx21_plus_co56");
                    } else {
                        println!(" net: eval_net_approx21");
                    }
                    d.map(|d| (raw_eps, d)).ok_or_else(|| {
                        format!(
                            "d_eps_nuc_dx({test_i}) lies outside the \
                             {species} species (net/private/net_eval.f90:224)"
                        )
                    })
                } else {
                    let v = net_info
                        .reaction_index_by_name("rn14_to_c12")
                        .map(|i| w.screened_rate[i - 1] / w.raw_rate[i - 1]);
                    println!(" net_test_partials");
                    v.map(|v| (v, 0.0)).ok_or_else(|| {
                        String::from(
                            "net_reaction(irn14_to_c12) is 0: this net has \
                             no rn14_to_c12 (net/private/net_eval.f90:294-296)",
                        )
                    })
                };
                if let Ok(mut g) = test_value.lock() {
                    *g = Some(v);
                }
            }

            if is_bad(raw_eps) {
                // `ierr = -1` and, with `report_ierr`, the list-directed
                // `'net_get returned bad eps_nuc', ierr`
                // (`star/private/net.f90:259-264`).
                if report_ierr {
                    println!(
                        "{}",
                        crate::solver::progress::list_text_int(
                            "net_get returned bad eps_nuc",
                            -1
                        )
                    );
                }
                if stop_for_bad_nums {
                    return Err(crate::solver::support::fatal_bad_num_error(
                        "do1_net",
                        format_args!(
                            "non-finite eps_nuc ({raw_eps}) at zone {k}"
                        ),
                    ));
                }
                return Err(StarError::MicrophysicsError(format!(
                    "do1_net: non-finite eps_nuc ({raw_eps}) at zone {k}"
                )));
            }
            // `call save_rates(s, n, k, ierr)` (`star/private/net.f90:266`).
            crate::state::zone_rates::save_rates_into(
                rates_k,
                nr,
                &w.raw_rate,
                &w.screened_rate,
                &w.eps_nuc_rate,
                &w.eps_neu_rate,
            );

            // `star/private/net.f90:296-331`: clip T derivatives, apply
            // non-local Ni/Co gamma attenuation (`:301-308`), clamp
            // `|eps_nuc| <= max_abs_eps_nuc` (zeroing partials), and
            // renormalize `eps_nuc_categories` before `eps_nuc_factor`.
            let mut eps_val = raw_eps;
            let mut deps_drho = raw_deps_drho;
            let mut deps_dt = if clipped_t { 0.0 } else { raw_deps_dt };
            if nonlocal_nico_kap_gamma > 0.0 && !nonlocal_nico_decay_heat {
                let mut tau_gamma = 0.0_f64;
                for kk in 0..=k {
                    let r = rmid_slice[kk];
                    tau_gamma += dm_slice[kk] / (PI4 * r * r);
                }
                tau_gamma *= nonlocal_nico_kap_gamma;
                eps_val *= 1.0 - spyres_math::exp(-tau_gamma);
            }
            let clamped_eps = eps_val.abs() > max_abs_eps_nuc;
            if clamped_eps {
                eps_val = max_abs_eps_nuc.copysign(eps_val);
                deps_drho = 0.0;
                deps_dt = 0.0;
            }

            // `star/private/net.f90:362-372, 381-390`: scale by
            // `eps_nuc_factor` when `!= 1` and re-check `is_bad(eps_nuc(k))`.
            if eps_fac == 1.0 {
                *eps_k = eps_val;
                *deps_d_k = deps_drho * rho_k;
                *deps_t_k = deps_dt * t_k;
            } else {
                *eps_k = eps_val * eps_fac;
                *deps_d_k = (deps_drho * rho_k) * eps_fac;
                *deps_t_k = (deps_dt * t_k) * eps_fac;
            }
            if is_bad(*eps_k) {
                // `star/private/net.f90:381-390`: `'k', k` and
                // `'s% eps_nuc(k)'`, then `show_stuff`, which stops before
                // its remaining writes.
                println!(
                    "{}",
                    crate::solver::progress::list_text_int(
                        "k",
                        i64::try_from(k + 1).unwrap_or(i64::MAX)
                    )
                );
                println!(
                    "{}",
                    crate::solver::progress::fmt1("s% eps_nuc(k)", &[*eps_k])
                );
                return Err(show_stuff(&rate_factors));
            }
            // `star/private/net.f90:255,365-372`: `eps_nuc_neu_total`
            // is not multiplied by `eps_nuc_factor`.
            *neu_k = raw_neu;

            match w.outputs() {
                NetWorkOutputs::DirectCgs {
                    eps_nuc_categories,
                    d_eps_nuc_dx,
                    dxdt,
                    d_dxdt_dt,
                    d_dxdt_drho,
                    d_dxdt_dx,
                } => {
                    *cats_k = scale_eps_nuc_categories(
                        eps_nuc_categories,
                        eps_val,
                        eps_fac,
                        true,
                    );
                    for i in 0..species {
                        let mut dxdt_i = dxdt[i];
                        if dxdt_fac != 1.0 {
                            dxdt_i *= dxdt_fac;
                        }
                        dxdt_k[i] = dxdt_i;
                    }
                    if skip_jacobian {
                        deps_x_k.fill(0.0);
                        ddxdt_d_k.fill(0.0);
                        ddxdt_t_k.fill(0.0);
                        ddxdt_x_k.fill(0.0);
                    } else {
                        let (
                            Some(d_eps_nuc_dx),
                            Some(d_dxdt_dt),
                            Some(d_dxdt_drho),
                            Some(d_dxdt_dx),
                        ) = (d_eps_nuc_dx, d_dxdt_dt, d_dxdt_drho, d_dxdt_dx)
                        else {
                            return Err(StarError::MicrophysicsError(
                                NetError::unset_after_just_dxdt("d_dxdt_dx")
                                    .to_string(),
                            ));
                        };
                        for i in 0..species {
                            deps_x_k[i] = if clamped_eps {
                                0.0
                            } else if eps_fac != 1.0 {
                                d_eps_nuc_dx[i] * eps_fac
                            } else {
                                d_eps_nuc_dx[i]
                            };
                            let mut d_rho = d_dxdt_drho[i];
                            if dxdt_fac != 1.0 {
                                d_rho *= dxdt_fac;
                            }
                            if !raw_drho_k.is_empty() {
                                raw_drho_k[i] = d_rho;
                            }
                            ddxdt_d_k[i] = d_rho * rho_k;
                            let d_t_scaled = if clipped_t {
                                0.0
                            } else {
                                let mut d_t = d_dxdt_dt[i];
                                if dxdt_fac != 1.0 {
                                    d_t *= dxdt_fac;
                                }
                                d_t
                            };
                            if !raw_dt_k.is_empty() {
                                raw_dt_k[i] = d_t_scaled;
                            }
                            ddxdt_t_k[i] =
                                if clipped_t { 0.0 } else { d_t_scaled * t_k };
                            let row_off = i * species;
                            for j in 0..species {
                                let mut jac = d_dxdt_dx[row_off + j];
                                if dxdt_fac != 1.0 {
                                    jac *= dxdt_fac;
                                }
                                ddxdt_x_k[row_off + j] = jac;
                            }
                        }
                    }
                }
                NetWorkOutputs::Molar {
                    eps_nuc_categories_mev,
                    d_eps_nuc_dy,
                    d_dydt_dy,
                    ..
                } => {
                    *cats_k = scale_eps_nuc_categories(
                        eps_nuc_categories_mev,
                        eps_val,
                        eps_fac,
                        false,
                    );
                    for i in 0..species {
                        let mut dxdt_i =
                            (Quad::from_f64(aion[i]) * dydt[i][0]).to_f64();
                        if dxdt_fac != 1.0 {
                            dxdt_i *= dxdt_fac;
                        }
                        dxdt_k[i] = dxdt_i;
                    }
                    if skip_jacobian {
                        deps_x_k.fill(0.0);
                        ddxdt_d_k.fill(0.0);
                        ddxdt_t_k.fill(0.0);
                        ddxdt_x_k.fill(0.0);
                    } else {
                        for i in 0..species {
                            let a_i = aion[i];
                            deps_x_k[i] = if clamped_eps {
                                0.0
                            } else {
                                let mut val = QCONV * d_eps_nuc_dy[i] / a_i;
                                if eps_fac != 1.0 {
                                    val *= eps_fac;
                                }
                                val
                            };
                            let mut d_rho =
                                (Quad::from_f64(a_i) * dydt[i][2]).to_f64();
                            if dxdt_fac != 1.0 {
                                d_rho *= dxdt_fac;
                            }
                            if !raw_drho_k.is_empty() {
                                raw_drho_k[i] = d_rho;
                            }
                            ddxdt_d_k[i] = d_rho * rho_k;
                            let d_t_scaled = if clipped_t {
                                0.0
                            } else {
                                let mut d_t =
                                    (Quad::from_f64(a_i) * dydt[i][1]).to_f64();
                                if dxdt_fac != 1.0 {
                                    d_t *= dxdt_fac;
                                }
                                d_t
                            };
                            if !raw_dt_k.is_empty() {
                                raw_dt_k[i] = d_t_scaled;
                            }
                            ddxdt_t_k[i] =
                                if clipped_t { 0.0 } else { d_t_scaled * t_k };
                            let row_off = i * species;
                            for j in 0..species {
                                let mut jac =
                                    d_dydt_dy[row_off + j] * a_i / aion[j];
                                if dxdt_fac != 1.0 {
                                    jac *= dxdt_fac;
                                }
                                ddxdt_x_k[row_off + j] = jac;
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    };

    // A screening hook that must not be called concurrently
    // (`parallel_safe`) is evaluated cell by cell on this thread; cells are
    // independent, so the results are the same.
    if other_screening
        .as_ref()
        .is_some_and(|h| !h.0.parallel_safe())
    {
        let s2 = species * species;
        let (raw_drho_slice, raw_dt_slice) = match raw {
            Some((r_d, r_t)) if !skip_jacobian => {
                (r_d.as_mut_slice(), r_t.as_mut_slice())
            }
            _ => (&mut [][..], &mut [][..]),
        };
        for k in 0..nz {
            let rd_k = if raw_drho_slice.is_empty() {
                &mut [][..]
            } else {
                &mut raw_drho_slice[k * species..(k + 1) * species]
            };
            let rt_k = if raw_dt_slice.is_empty() {
                &mut [][..]
            } else {
                &mut raw_dt_slice[k * species..(k + 1) * species]
            };
            cell(
                k,
                &mut eps_nuc[k],
                &mut d_eps_dlnd[k],
                &mut d_eps_dlnt[k],
                &mut eps_neu[k],
                &mut eps_cats[k],
                &mut d_eps_dx[k * species..(k + 1) * species],
                &mut dxdt_nuc[k * species..(k + 1) * species],
                &mut d_dxdt_dlnd[k * species..(k + 1) * species],
                &mut d_dxdt_dlnt[k * species..(k + 1) * species],
                &mut d_dxdt_dx[k * s2..(k + 1) * s2],
                rd_k,
                rt_k,
                &mut zone_rates[k * rate_stride..(k + 1) * rate_stride],
            )?;
        }
        return Ok(());
    }

    let raw_iter = match raw {
        Some((r_d, r_t)) if !skip_jacobian => rayon::iter::Either::Left(
            r_d.par_chunks_mut(species).zip(r_t.par_chunks_mut(species)),
        ),
        _ => rayon::iter::Either::Right(
            (0..nz).into_par_iter().map(|_| (&mut [][..], &mut [][..])),
        ),
    };

    (
        eps_nuc.par_iter_mut(),
        d_eps_dlnd.par_iter_mut(),
        d_eps_dlnt.par_iter_mut(),
        eps_neu.par_iter_mut(),
        eps_cats.par_iter_mut(),
        d_eps_dx.par_chunks_mut(species),
        dxdt_nuc.par_chunks_mut(species),
        d_dxdt_dlnd.par_chunks_mut(species),
        d_dxdt_dlnt.par_chunks_mut(species),
        d_dxdt_dx.par_chunks_mut(species * species),
        raw_iter,
        zone_rates.par_chunks_mut(rate_stride),
    )
        .into_par_iter()
        .enumerate()
        .try_for_each(
            |(k, (a, b, c, d, e, f, g, h, i, j, (rd, rt), r))| {
                cell(k, a, b, c, d, e, f, g, h, i, j, rd, rt, r)
            },
        )?;
    if test_reached.into_inner() {
        model.aux.solver_test_partials_var = test_var;
        model.aux.solver_test_partials_dx_sink = test_dx_sink;
    }
    // `star/private/net.f90:289-292`: copy the network's value.
    if let Some(v) = test_value.into_inner().ok().flatten() {
        let (val, dval) = v.map_err(|msg| {
            StarError::InvalidInput(format!(
                "solver_test_net_partials: {msg}; upstream reads outside the \
                 array here, so there is no defined value to reproduce (#169)"
            ))
        })?;
        model.aux.solver_test_partials_val = val;
        model.aux.solver_test_partials_dval_dx = dval;
    }
    Ok(())
}
