// SPDX-License-Identifier: GPL-3.0-or-later
//! The SPYRES counterpart of each wrapped MESA routine (hand-written, one
//! entry per routine; the routine names follow the port manifest
//! `benchmarks/dashboard/port_manifest/star__solver.toml` `routine_map`).

use spyres_eos::EosEvalOutput;
use spyres_replay::record::{Record, Value};
use spyres_star::state::model::StarModel;
use spyres_star::state::star_ad::StarAdOrder1;

use crate::access::ad_to_mesa;

/// How cell `k` sits in the hydrated model.
#[derive(Debug, Clone, Copy)]
pub enum Cells {
    /// MESA's whole model (`nz` from the record's `ctx_nz`; captures
    /// without it hold cells `1..=k`), cell `k` at index `k - 1`; cells the
    /// record does not set stay poisoned.
    Model,
    /// A one-cell model holding cell `k` at index 0, for a counterpart that
    /// only exists as a sweep over all cells.
    Single,
}

/// Values a counterpart returns, by MESA dummy name (without `arg_`),
/// compared with the exit record's `arg_<name>` entries.
pub type Outputs = Vec<(&'static str, Value)>;

/// Rust call of one routine on a hydrated model (0-based `k`).
pub type Call = fn(&mut StarModel, usize, &Record) -> Result<Outputs, String>;

/// One binding.
pub struct Binding {
    /// Model layout.
    pub cells: Cells,
    /// Rust call.
    pub call: Call,
}

fn vec_arg<'r>(r: &'r Record, name: &str) -> Result<&'r [f64], String> {
    match r.value(name) {
        Some(Value::Vec(v)) => Ok(v),
        other => Err(format!("{name}: expected a vector, found {other:?}")),
    }
}

fn opt_real(r: &Record, name: &str) -> Result<Option<f64>, String> {
    match r.value(name) {
        None | Some(Value::Missing) => Ok(None),
        Some(Value::Real(x)) => Ok(Some(*x)),
        other => Err(format!("{name}: expected a real, found {other:?}")),
    }
}

fn logical(r: &Record, name: &str) -> Result<bool, String> {
    match r.value(name) {
        Some(Value::Logical(b)) => Ok(*b),
        other => Err(format!("{name}: expected a logical, found {other:?}")),
    }
}

fn ad(x: &StarAdOrder1) -> Value {
    Value::Ad(Box::new(ad_to_mesa(x)))
}

/// `store_eos_for_cell(s, k, res, d_dlnd, d_dlnT, d_dxa, ierr)`: the
/// explicit EOS results come from the entry record; `d_dxa` is MESA's
/// `(num_eos_d_dxa_results, species)` array in column-major order.
fn store_eos(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let res = vec_arg(r, "arg_res")?;
    let dd = vec_arg(r, "arg_d_dlnd")?;
    let dt = vec_arg(r, "arg_d_dlnt")?;
    let dxa = vec_arg(r, "arg_d_dxa")?;
    let mut out = EosEvalOutput::zeros(dxa.len() / 2);
    out.res.copy_from_slice(res);
    out.d_dlnd.copy_from_slice(dd);
    out.d_dln_t.copy_from_slice(dt);
    for (j, pair) in dxa.as_chunks::<2>().0.iter().enumerate() {
        out.d_dxa[j] = *pair;
    }
    spyres_star::micro::micro::store_eos_for_cell(m, k, &out)
        .map_err(|e| e.to_string())?;
    Ok(Vec::new())
}

/// `do1_mlt_2(s, k, make_gradr_sticky_in_solver_iters, ierr,
/// mixing_length_alpha_in, gradL_composition_term_in)`, the optional
/// inputs recorded as `NA` when absent.
fn do1_mlt_2(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let alpha = opt_real(r, "arg_mixing_length_alpha_in")?;
    let gradl = opt_real(r, "arg_gradl_composition_term_in")?;
    let sticky = spyres_star::hydro::vars::do1_mlt_2(m, k, alpha, gradl)
        .map_err(|e| e.to_string())?;
    Ok(vec![(
        "make_gradr_sticky_in_solver_iters",
        Value::Logical(sticky),
    )])
}

/// `calc_Ptot_ad_tw(s, k, skip_Peos, skip_mlt_Pturb, Ptot_ad, d_Ptot_dxa,
/// ierr)`: the counterpart covers `skip_Peos = .false.`,
/// `skip_mlt_Pturb = .true.` and has no `d_Ptot_dxa`.
fn calc_ptot(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let skip_peos = logical(r, "arg_skip_peos")?;
    let skip_pturb = logical(r, "arg_skip_mlt_pturb")?;
    if skip_peos || !skip_pturb {
        return Err(format!(
            "no counterpart for skip_Peos={skip_peos}, \
             skip_mlt_Pturb={skip_pturb}"
        ));
    }
    let x = spyres_star::hydro::momentum::calc_ptot_ad_tw(m, k, false);
    Ok(vec![("ptot_ad", ad(&x))])
}

/// Binding of family `fam` (`DO_EOS_FOR_CELL`, ...).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn get(fam: &str) -> Option<Binding> {
    use spyres_star::hydro;
    let model = |call: Call| {
        Some(Binding {
            cells: Cells::Model,
            call,
        })
    };
    match fam {
        // routine_map: do_eos_for_cell -> star_lib.rs::star_do_eos_for_cell
        "DO_EOS_FOR_CELL" => model(|m, k, _| {
            spyres_star::state::star_lib::star_do_eos_for_cell(m, k)
                .map_err(|e| e.to_string())?;
            Ok(Vec::new())
        }),
        // routine_map: store_eos_for_cell -> micro.rs::store_eos_for_cell
        "STORE_EOS_FOR_CELL" => model(store_eos),
        // No per-cell counterpart: do1_neu_kap's neutrino half is the sweep
        // micro.rs::do_neu (do_neu_inner), run on a one-cell model.
        "DO_NEU_FOR_CELL" => Some(Binding {
            cells: Cells::Single,
            call: |m, _, _| {
                spyres_star::micro::micro::do_neu(m)
                    .map_err(|e| e.to_string())?;
                Ok(Vec::new())
            },
        }),
        // Live: hydro/vars.rs set_mlt_vars_for_cell and predictive_mix.rs.
        "DO1_MLT_2" => model(do1_mlt_2),
        // Live: hydro/momentum.rs get_dptot_face_info.
        "CALC_PTOT_AD_TW" => model(calc_ptot),
        // Live: momentum, temperature and Riemann equations.
        "GET_AREA_INFO_OPT_TIME_CENTER" => model(|m, k, _| {
            let (area, inv_r2) =
                hydro::momentum::get_area_info_opt_time_center(m, k);
            Ok(vec![("area", ad(&area)), ("inv_r2", ad(&inv_r2))])
        }),
        // Live: hydro/energy.rs get1_energy_eqn.
        "SET_ENERGY_EQN_SCAL" => model(|m, k, _| {
            let scal = hydro::energy::set_energy_eqn_scal(m, k)
                .map_err(|e| e.to_string())?;
            Ok(vec![("scal", Value::Real(scal))])
        }),
        // Live: hydro/work.rs (energy equation work terms).
        "GET_DKE_DT_DPE_DT" => model(|m, k, r| {
            let dt = match r.value("arg_dt") {
                Some(Value::Real(x)) => *x,
                other => return Err(format!("arg_dt: {other:?}")),
            };
            let x = hydro::cell_energy::get_dke_dt_dpe_dt(m, k, dt);
            Ok(vec![
                ("dke_dt", Value::Real(x.dke_dt)),
                ("d_dkedt_dv00", Value::Real(x.d_dkedt_dv00)),
                ("d_dkedt_dvp1", Value::Real(x.d_dkedt_dvp1)),
                ("dpe_dt", Value::Real(x.dpe_dt)),
                ("d_dpedt_dlnr00", Value::Real(x.d_dpedt_dlnr00)),
                ("d_dpedt_dlnrp1", Value::Real(x.d_dpedt_dlnrp1)),
            ])
        }),
        // Live: hydro/momentum.rs (other_ad only; accel_ad, uq_ad and
        // other are not returned).
        "EXPECTED_NON_HSE_TERM" => model(|m, k, _| {
            let x = hydro::momentum::expected_non_hse_term(m, k);
            Ok(vec![("other_ad", ad(&x))])
        }),
        // Live: hydro/temperature.rs do1_dlnT_dm_eqn.
        "EVAL_DLNPDM_QHSE" => model(|m, k, _| {
            let (dlnpdm, ppoint) = hydro::temperature::eval_dlnpdm_qhse(m, k)
                .map_err(|e| e.to_string())?;
            Ok(vec![("dlnpdm_qhse", ad(&dlnpdm)), ("ppoint", ad(&ppoint))])
        }),
        // Live: mix/mix_info.rs.
        "SWITCH_TO_RADIATIVE" => model(|m, k, _| {
            hydro::vars::switch_to_radiative(m, k);
            Ok(Vec::new())
        }),
        _ => None,
    }
}
