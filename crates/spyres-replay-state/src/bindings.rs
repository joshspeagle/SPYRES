// SPDX-License-Identifier: GPL-3.0-or-later
//! The SPYRES counterpart of each wrapped MESA routine (hand-written, one
//! entry per routine; the routine names follow the port manifest
//! `benchmarks/dashboard/port_manifest/star__solver.toml` `routine_map`).

use spyres_eos::EosEvalOutput;
use spyres_replay::record::{Record, Value};
use spyres_star::controls::VarLayout;
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::state::model::StarModel;
use spyres_star::state::star_ad::StarAdOrder1;

use crate::access::ad_to_mesa;
use crate::POISON;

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
    /// Entry fields the call reads from the record itself (not hydrated
    /// into the model, not reported as missing a counterpart).
    pub record_inputs: &'static [&'static str],
}

/// Fields the equation bindings read from the record: MESA's solver
/// arrays, which SPYRES keeps in a [`HenyeySystem`], not on the model.
const HENYEY_INPUTS: &[&str] = &[
    "equ",
    "lblk",
    "dblk",
    "ublk",
    "x_scale",
    "x_scale@k-1",
    "x_scale@k+1",
    "nvar_hydro",
    "i_lnd",
    "i_lnT",
    "i_lnR",
    "i_lum",
    "i_v",
    "i_u",
    "i_w",
    "i_Hp",
    "i_w_div_wc",
    "i_j_rot",
    "i_dlnE_dt",
    "i_dv_dt",
];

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

fn int(r: &Record, name: &str) -> Result<i64, String> {
    match r.value(name) {
        Some(Value::Int(i)) => Ok(*i),
        other => Err(format!("{name}: expected an integer, found {other:?}")),
    }
}

/// `n` as MESA's integer (`-1` if it does not fit, which no index does).
fn mesa_int(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(-1)
}

/// Checks that the record's 1-based MESA variable and equation indices
/// equal the SPYRES layout's 0-based slots plus one (0 when absent), so
/// the solver arrays need no permutation.
fn check_layout(lay: &VarLayout, r: &Record) -> Result<(), String> {
    let one = |i: Option<usize>| i.map_or(0, |i| mesa_int(i + 1));
    let pairs = [
        ("i_lnd", Some(lay.i_lnd)),
        ("i_lnT", Some(lay.i_lnt)),
        ("i_lnR", Some(lay.i_lnr)),
        ("i_lum", Some(lay.i_lum)),
        ("i_v", lay.i_v),
        ("i_u", lay.i_u),
        ("i_w", lay.i_w),
        ("i_Hp", lay.i_hp),
        ("i_w_div_wc", lay.i_w_div_wc),
        ("i_j_rot", None),
        ("i_dlnE_dt", Some(lay.i_dlne_dt)),
        ("i_dv_dt", Some(lay.i_dv_dt)),
    ];
    for (name, slot) in pairs {
        if r.value(name).is_none() {
            continue;
        }
        let mesa = int(r, name)?;
        if mesa != one(slot) {
            return Err(format!(
                "{name} = {mesa} in MESA, SPYRES layout gives {}",
                one(slot)
            ));
        }
    }
    let nvh = int(r, "nvar_hydro")?;
    if nvh != mesa_int(lay.nvar_hydro) {
        return Err(format!(
            "nvar_hydro = {nvh} in MESA, {} in SPYRES",
            lay.nvar_hydro
        ));
    }
    Ok(())
}

/// Side of MESA's square `(n, n)` block slice of a record entry.
fn block_side(v: &[f64]) -> Result<usize, String> {
    let n = v.len().isqrt();
    if n * n == v.len() {
        Ok(n)
    } else {
        Err(format!("block of {} entries is not square", v.len()))
    }
}

/// A [`HenyeySystem`] holding MESA's solver arrays of cell `k` at entry:
/// `x_scale(:, k-1:k+1)`, `equ(:, k)` and the `(nvar, nvar)` blocks at
/// `k` (MESA column-major, equation index fastest; SPYRES row-major).
/// Every other cell holds [`POISON`]. The species equations are coupled
/// when MESA's `nvar` is `nvar_total` (`hydro_eqns.f90` passes the
/// solver's `nvar`).
fn henyey_from_entry(
    model: &mut StarModel,
    k: usize,
    rec: &Record,
) -> Result<HenyeySystem, String> {
    model.layout = VarLayout::from_controls(model.species, &model.controls);
    check_layout(&model.layout, rec)?;
    let arg_nvar = int(rec, "arg_nvar")?;
    let include_chem = arg_nvar > mesa_int(model.layout.nvar_hydro);
    let nvar = model.layout.nvar(include_chem);
    if arg_nvar != mesa_int(nvar) {
        return Err(format!("nvar = {arg_nvar} in MESA, {nvar} in SPYRES"));
    }
    let nz = model.nz;
    let mut sys = HenyeySystem::new(nz, nvar, vec![POISON; nz * nvar]);
    sys.equ.fill(POISON);
    for blk in [&mut sys.lblk, &mut sys.dblk, &mut sys.ublk] {
        blk.fill(POISON);
    }
    let cells = [
        ("x_scale@k-1", k.checked_sub(1)),
        ("x_scale", Some(k)),
        ("x_scale@k+1", (k + 1 < nz).then_some(k + 1)),
    ];
    for (name, at) in cells {
        let Some(at) = at else { continue };
        let xs = vec_arg(rec, name)?;
        sys.x_scale[at * nvar..(at + 1) * nvar].copy_from_slice(&xs[..nvar]);
    }
    let equ = vec_arg(rec, "equ")?;
    sys.equ[k * nvar..(k + 1) * nvar].copy_from_slice(&equ[..nvar]);
    for name in ["lblk", "dblk", "ublk"] {
        let mesa = vec_arg(rec, name)?;
        let side = block_side(mesa)?;
        let blk = match name {
            "lblk" => &mut sys.lblk,
            "dblk" => &mut sys.dblk,
            _ => &mut sys.ublk,
        };
        for i in 0..nvar {
            for j in 0..nvar {
                blk[k * nvar * nvar + i * nvar + j] = mesa[i + j * side];
            }
        }
    }
    Ok(sys)
}

/// MESA-shaped exit values of the solver arrays of cell `k`: the entry
/// slices with the `nvar` part replaced by the system's.
fn henyey_outputs(
    sys: &HenyeySystem,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let nvar = sys.nvar;
    let mut equ = vec_arg(r, "equ")?.to_vec();
    equ[..nvar].copy_from_slice(&sys.equ[k * nvar..(k + 1) * nvar]);
    let mut out = vec![("equ", Value::Vec(equ))];
    for (name, blk) in [
        ("lblk", &sys.lblk),
        ("dblk", &sys.dblk),
        ("ublk", &sys.ublk),
    ] {
        let mut mesa = vec_arg(r, name)?.to_vec();
        let side = block_side(&mesa)?;
        for i in 0..nvar {
            for j in 0..nvar {
                mesa[i + j * side] = blk[k * nvar * nvar + i * nvar + j];
            }
        }
        out.push((name, Value::Vec(mesa)));
    }
    Ok(out)
}

/// `eval_eps_grav_and_partials(s, k, ierr)`: the per-cell body of the
/// `hydro/eps_grav.rs::eval_eps_grav` sweep for cell `k` (its checks,
/// `eval_eps_grav_cell`, the `eps_grav_factor` scaling and
/// `fill_d_eps_grav_dx_cell`), in the sweep's order.
fn eps_grav_cell(m: &mut StarModel, k: usize) -> Result<(), String> {
    use spyres_star::hydro::eps_grav::{
        eval_eps_grav_cell, fill_d_eps_grav_dx_cell,
    };
    if m.dt <= 0.0 {
        return Err(format!("non-positive dt ({})", m.dt));
    }
    if m.controls.use_other_eps_grav {
        return Err("use_other_eps_grav hook is not ported".into());
    }
    let species = m.species;
    let inc_comp = m.controls.include_composition_in_eps_grav && species > 0;
    let (ad, used_std) = eval_eps_grav_cell(
        m,
        k,
        m.controls.gamma_ln_s_eps_grav_full_on,
        m.controls.gamma_ln_s_eps_grav_full_off,
        None,
    )
    .map_err(|e| e.to_string())?;
    *m.eps_grav_ad
        .get_mut(k)
        .ok_or("eps_grav_ad shorter than nz")? = ad;
    if let Some(d) = m.aux.d_eps_grav_dx.get_mut(k * species..(k + 1) * species)
    {
        d.fill(0.0);
    }
    let dt = m.dt;
    fill_d_eps_grav_dx_cell(m, k, used_std, inc_comp, dt);
    m.eps_grav_ad[k] = m.controls.eps_grav_factor * m.eps_grav_ad[k];
    Ok(())
}

/// `do1_energy_eqn(s, k, do_chem, nvar, ierr)`: the live per-cell body of
/// `assemble_henyey_system` (`hydro/eqns.rs`), which also stores
/// `ergs_error(k)` and `FdotV_drag_energy(k)`. MESA evaluates `eps_grav`
/// inside the equation (`setup_eps_grav`, `hydro_energy.f90:406-410`),
/// SPYRES in the earlier `eval_eps_grav` sweep; the binding runs that
/// sweep's step for cell `k` first, so both start from the same state.
fn do1_energy_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let do_chem = logical(r, "arg_do_chem")?;
    let mut sys = henyey_from_entry(m, k, r)?;
    if spyres_star::hydro::energy::eps_grav_form(m) {
        eps_grav_cell(m, k)?;
    }
    let ergs = spyres_star::hydro::energy::do1_energy_eqn_with_ergs_error(
        m, k, do_chem, &mut sys,
    )
    .map_err(|e| e.to_string())?;
    let drag = spyres_star::hydro::energy::fdotv_drag_energy_value(m, k);
    for (v, x) in [
        (&mut m.aux.ergs_error, ergs),
        (&mut m.aux.fdotv_drag_energy, drag),
    ] {
        *v.get_mut(k).ok_or("aux array shorter than nz")? = x;
    }
    henyey_outputs(&sys, k, r)
}

/// `do1_momentum_eqn(s, k, nvar, ierr)`: the live per-face body of
/// `assemble_henyey_system` without `u_flag`, which also stores
/// `dvdt_drag(k)`. Face 1 is the surface boundary condition there.
fn do1_momentum_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    if k == 0 || m.controls.u_flag {
        return Err("no counterpart for face 1 or u_flag".into());
    }
    let mut sys = henyey_from_entry(m, k, r)?;
    spyres_star::hydro::momentum::try_do1_momentum_eqn(m, k, &mut sys)
        .map_err(|e| e.to_string())?;
    let drag = spyres_star::hydro::momentum::dvdt_drag_value(m, k);
    *m.aux
        .dvdt_drag
        .get_mut(k)
        .ok_or("aux array shorter than nz")? = drag;
    henyey_outputs(&sys, k, r)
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
            record_inputs: &[],
        })
    };
    let henyey = |call: Call| {
        Some(Binding {
            cells: Cells::Model,
            call,
            record_inputs: HENYEY_INPUTS,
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
            record_inputs: &[],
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
        // routine_map: eval_eps_grav_and_partials -> hydro/eps_grav.rs
        // eval_eps_grav (a sweep); bound to the sweep's per-cell step.
        "EVAL_EPS_GRAV_AND_PARTIALS" => model(|m, k, _| {
            eps_grav_cell(m, k)?;
            Ok(Vec::new())
        }),
        // routine_map: do1_energy_eqn -> hydro/energy.rs::do1_energy_eqn;
        // live: the per-cell body of hydro/eqns.rs assemble_henyey_system.
        "DO1_ENERGY_EQN" => henyey(do1_energy_eqn),
        // routine_map: do1_momentum_eqn -> hydro/momentum.rs; live as above.
        "DO1_MOMENTUM_EQN" => henyey(do1_momentum_eqn),
        _ => None,
    }
}
