// SPDX-License-Identifier: GPL-3.0-or-later
//! The SPYRES counterpart of each wrapped MESA routine (hand-written, one
//! entry per routine; the routine names follow the port manifest
//! `benchmarks/dashboard/port_manifest/star__solver.toml` `routine_map`).

use spyres_const::LN10;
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
    /// into the model, not reported as missing a counterpart), in groups.
    pub record_inputs: &'static [&'static [&'static str]],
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
    "i_du_dt",
    "i_dlnd_dt",
    "i_equL",
    "i_dlnR_dt",
    "i_dalpha_RTI_dt",
    "i_detrb_dt",
    "i_equ_Hp",
    "i_equ_w_div_wc",
];

/// Burning partials the chemistry binding converts to SPYRES's log form.
const CHEM_INPUTS: &[&str] = &["d_dxdt_nuc_dRho", "d_dxdt_nuc_dT"];

fn vec_arg<'r>(r: &'r Record, name: &str) -> Result<&'r [f64], String> {
    match r.value(name) {
        Some(Value::Vec(v)) => Ok(v),
        other => Err(format!("{name}: expected a vector, found {other:?}")),
    }
}

/// A vector argument of exactly `n` entries, or of at least `n` with
/// `at_least`.
fn vec_len<'r>(
    r: &'r Record,
    name: &str,
    n: usize,
    at_least: bool,
) -> Result<&'r [f64], String> {
    let v = vec_arg(r, name)?;
    if v.len() == n || (at_least && v.len() > n) {
        Ok(v)
    } else {
        Err(format!("{name}: {} entries, expected {n}", v.len()))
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
        ("i_dlnd_dt", Some(lay.i_dlnd_dt)),
        ("i_equL", Some(lay.i_equ_l)),
        ("i_dlnR_dt", lay.i_dlnr_dt),
        ("i_dalpha_RTI_dt", lay.i_dalpha_rti_dt),
        ("i_detrb_dt", lay.i_turbulent_energy),
        ("i_equ_Hp", lay.i_equ_hp),
        ("i_equ_w_div_wc", lay.i_equ_w_div_wc),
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
    // MESA keeps the momentum equation in `i_dv_dt` or, with `u_flag`, in
    // `i_du_dt` (the other 0; `alloc.f90:2372-2386`); SPYRES in `i_dv_dt`.
    let dv = r.value("i_dv_dt").map(|_| int(r, "i_dv_dt")).transpose()?;
    let du = r.value("i_du_dt").map(|_| int(r, "i_du_dt")).transpose()?;
    let momentum = if lay.i_u.is_some() { du } else { dv };
    if let Some(mesa) = momentum {
        if mesa != one(Some(lay.i_dv_dt)) {
            return Err(format!(
                "momentum equation {mesa} in MESA, SPYRES layout gives {}",
                one(Some(lay.i_dv_dt))
            ));
        }
    }
    if r.value("nvar_hydro").is_some() {
        let nvh = int(r, "nvar_hydro")?;
        if nvh != mesa_int(lay.nvar_hydro) {
            return Err(format!(
                "nvar_hydro = {nvh} in MESA, {} in SPYRES",
                lay.nvar_hydro
            ));
        }
    }
    Ok(())
}

/// Sets the layout flags from MESA's variable indices where the record
/// holds them: `set_var_info` gives `i_v`, `i_u` and `i_w_div_wc` a slot
/// exactly when `v_flag`, `u_flag` and `w_div_wc_flag` are set
/// (`alloc.f90:2301-2366`), and an equation routine reads the index, not
/// the flag.
fn flags_from_indices(m: &mut StarModel, r: &Record) -> Result<(), String> {
    let c = &mut m.controls;
    for (name, flag) in [
        ("i_v", &mut c.v_flag),
        ("i_u", &mut c.u_flag),
        ("i_w_div_wc", &mut c.w_div_wc_flag),
    ] {
        if r.value(name).is_some() {
            *flag = int(r, name)? > 0;
        }
    }
    Ok(())
}

/// Side of MESA's square `(n, n)` block slice of a record entry.
/// Side of a square MESA block of at least `nvar` rows.
fn block_side(v: &[f64], nvar: usize) -> Result<usize, String> {
    let n = v.len().isqrt();
    if n * n == v.len() && n >= nvar {
        Ok(n)
    } else {
        Err(format!(
            "block of {} entries is not square with side >= {nvar}",
            v.len()
        ))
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
    flags_from_indices(model, rec)?;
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
        let xs = vec_len(rec, name, nvar, true)?;
        sys.x_scale[at * nvar..(at + 1) * nvar].copy_from_slice(&xs[..nvar]);
    }
    let equ = vec_len(rec, "equ", nvar, true)?;
    sys.equ[k * nvar..(k + 1) * nvar].copy_from_slice(&equ[..nvar]);
    for name in ["lblk", "dblk", "ublk"] {
        let mesa = vec_arg(rec, name)?;
        let side = block_side(mesa, nvar)?;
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
    let mut equ = vec_len(r, "equ", nvar, true)?.to_vec();
    equ[..nvar].copy_from_slice(&sys.equ[k * nvar..(k + 1) * nvar]);
    let mut out = vec![("equ", Value::Vec(equ))];
    for (name, blk) in [
        ("lblk", &sys.lblk),
        ("dblk", &sys.dblk),
        ("ublk", &sys.ublk),
    ] {
        let mut mesa = vec_arg(r, name)?.to_vec();
        let side = block_side(&mesa, nvar)?;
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
        eval_eps_grav_cell_terms, fill_d_eps_grav_dx_cell,
    };
    if m.dt <= 0.0 {
        return Err(format!("non-positive dt ({})", m.dt));
    }
    if m.controls.use_other_eps_grav {
        return Err("use_other_eps_grav hook is not ported".into());
    }
    let species = m.species;
    let inc_comp = m.controls.include_composition_in_eps_grav && species > 0;
    let (ad, used_std, comp) = eval_eps_grav_cell_terms(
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
    if let Some(c) = comp {
        *m.aux
            .eps_grav_composition_term
            .get_mut(k)
            .ok_or("eps_grav_composition_term shorter than nz")? = c;
    }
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
    let terms = spyres_star::hydro::energy::do1_energy_eqn_terms(
        m, k, do_chem, &mut sys,
    )
    .map_err(|e| e.to_string())?;
    let drag = spyres_star::hydro::energy::fdotv_drag_energy_value(m, k);
    for (v, x) in [
        (&mut m.aux.ergs_error, terms.ergs_error),
        (&mut m.aux.fdotv_drag_energy, drag),
    ] {
        *v.get_mut(k).ok_or("aux array shorter than nz")? = x;
    }
    let mut out = henyey_outputs(&sys, k, r)?;
    // Per-cell values upstream stores beside the residual
    // (hydro_energy.f90:94-99, 462-465); SPYRES returns them.
    out.extend([
        ("dL_dm", Value::Real(terms.dl_dm)),
        ("dwork_dm", Value::Real(terms.dwork_dm)),
        ("energy_sources", Value::Real(terms.energy_sources)),
        ("energy_others", Value::Real(terms.energy_others)),
        ("dedt", Value::Real(terms.dedt)),
        ("dkedt", Value::Real(terms.dkedt)),
        ("dpedt", Value::Real(terms.dpedt)),
    ]);
    Ok(out)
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

/// `do1_density_eqn(s, k, nvar, ierr)`: called for every cell by
/// `assemble_henyey_system` (`hydro/eqns.rs`).
fn do1_density_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let mut sys = henyey_from_entry(m, k, r)?;
    spyres_star::hydro::eqns::do1_density_eqn(m, k, &mut sys)
        .map_err(|e| e.to_string())?;
    henyey_outputs(&sys, k, r)
}

/// `do1_dlnT_dm_eqn(s, k, nvar, ierr)`: `assemble_henyey_system` calls
/// `try_do1_temperature_eqn` for every cell without `RSP2_flag`; MESA
/// calls `do1_dlnT_dm_eqn` for `k > 1` or with `use_RSP_L_eqn_outer_BC`
/// (`hydro_eqns.f90:251-264`), and the SPYRES function returns at the
/// surface cell otherwise.
fn do1_dlnt_dm_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    if m.controls.rsp2_flag {
        return Err("RSP2_flag: SPYRES has no per-cell counterpart".into());
    }
    let mut sys = henyey_from_entry(m, k, r)?;
    spyres_star::hydro::temperature::try_do1_temperature_eqn(m, k, &mut sys)
        .map_err(|e| e.to_string())?;
    // Stored after the equation as hydro/eqns.rs assemble_henyey_system
    // does (hydro_temperature.f90:111-123).
    if let Some((fr, fl)) =
        spyres_star::hydro::temperature::alt_dlnt_dm_flux_limit_record(m, k)
    {
        for (v, x) in [
            (&mut m.aux.flux_limit_r, fr),
            (&mut m.aux.flux_limit_lambda, fl),
        ] {
            *v.get_mut(k).ok_or("aux array shorter than nz")? = x;
        }
    }
    henyey_outputs(&sys, k, r)
}

/// `do1_chem_eqns(s, k, nvar, ierr)`: called by `assemble_henyey_system`
/// when the species are coupled. SPYRES stores the burning partials in log
/// form, formed in `micro/net.rs` as `d_dxdt_drho * rho` and
/// `d_dxdt_dt * T`; MESA stores `d_dxdt_nuc_drho` and `d_dxdt_nuc_dT` and
/// multiplies by `rho(k)` and `T(k)` in the equation
/// (`hydro_chem_eqns.f90:167-170`). The binding forms the SPYRES values
/// from the entry record the same way.
fn do1_chem_eqns(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let mut sys = henyey_from_entry(m, k, r)?;
    if sys.nvar <= m.layout.nvar_hydro {
        return Err("species equations not coupled (nvar = nvar_hydro)".into());
    }
    let species = m.species;
    let rho = crate::access::real(
        r.value("rho").ok_or("rho missing from the entry record")?,
    )?;
    let t = crate::access::real(
        r.value("T").ok_or("T missing from the entry record")?,
    )?;
    for (name, scale, dst) in [
        ("d_dxdt_nuc_dRho", rho, &mut m.d_dxdt_nuc_dlnd),
        ("d_dxdt_nuc_dT", t, &mut m.d_dxdt_nuc_dlnt),
    ] {
        let src = vec_arg(r, name)?;
        if dst.len() < (k + 1) * species {
            dst.resize(m.nz * species, POISON);
        }
        for j in 0..species {
            dst[k * species + j] = src[j] * scale;
        }
    }
    spyres_star::hydro::eqns::try_do1_chem_eqns(m, k, &mut sys)
        .map_err(|e| e.to_string())?;
    henyey_outputs(&sys, k, r)
}

/// `do1_radius_eqn(s, k, nvar, ierr)`: called by `assemble_henyey_system`
/// when the layout has `i_dlnR_dt` (`v_flag` or `u_flag`).
fn do1_radius_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let mut sys = henyey_from_entry(m, k, r)?;
    if m.layout.i_dlnr_dt.is_none() {
        return Err("layout has no i_dlnR_dt".into());
    }
    spyres_star::hydro::momentum::do1_radius_eqn(m, k, &mut sys)
        .map_err(|e| e.to_string())?;
    henyey_outputs(&sys, k, r)
}

/// `do1_Riemann_momentum_eqn(s, k, nvar, ierr)`: the `u_flag` momentum
/// branch of `assemble_henyey_system` for faces `k > 1`.
fn do1_riemann_momentum_eqn(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    if k == 0 || !m.controls.u_flag {
        return Err("no counterpart for face 1 or without u_flag".into());
    }
    let mut sys = henyey_from_entry(m, k, r)?;
    spyres_star::hydro::riemann_eqns::try_do1_riemann_momentum_eqn(
        m, k, None, &mut sys,
    )
    .map_err(|e| e.to_string())?;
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
    if dxa.len() % 2 != 0 {
        return Err(format!("arg_d_dxa: odd length {}", dxa.len()));
    }
    let mut out = EosEvalOutput::zeros(dxa.len() / 2);
    for (name, src, dst) in [
        ("arg_res", res, &mut out.res[..]),
        ("arg_d_dlnd", dd, &mut out.d_dlnd[..]),
        ("arg_d_dlnt", dt, &mut out.d_dln_t[..]),
    ] {
        if src.len() != dst.len() {
            return Err(format!(
                "{name}: {} entries, expected {}",
                src.len(),
                dst.len()
            ));
        }
        dst.copy_from_slice(src);
    }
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
/// ierr)`, which has two live counterparts (neither returns `d_Ptot_dxa`):
/// with `skip_mlt_Pturb = .true.` the momentum equation's
/// `hydro/momentum.rs::calc_ptot_ad_tw`; with `skip_mlt_Pturb = .false.`
/// under `u_flag` the Riemann solver's `hydro/riemann_ad.rs::calc_ptot_cell_ad`
/// (`hydro_riemann.f90:218,353,355`; the recorded `k` is the cell passed,
/// so no `m1` shift). `skip_Peos = .true.` and the energy equation's
/// `skip_mlt_Pturb = .false.` call (`hydro_energy.f90:865`) are not bound.
fn calc_ptot(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    let skip_peos = logical(r, "arg_skip_peos")?;
    let skip_pturb = logical(r, "arg_skip_mlt_pturb")?;
    let x = match (skip_peos, skip_pturb, m.controls.u_flag) {
        (false, true, _) => {
            spyres_star::hydro::momentum::calc_ptot_ad_tw(m, k, false)
        }
        (false, false, true) => {
            spyres_star::hydro::riemann_ad::calc_ptot_cell_ad(
                m, k, false, false,
            )
        }
        _ => {
            return Err(format!(
                "no counterpart for skip_Peos={skip_peos}, \
                 skip_mlt_Pturb={skip_pturb} without u_flag"
            ))
        }
    };
    // `d_Ptot_dxa(j)` (star_utils.f90:3404-3407); MESA's dummy has
    // `species` entries.
    let d_dxa = (0..m.species)
        .map(|j| spyres_star::hydro::momentum::d_ptot_dxa(m, k, j))
        .collect();
    Ok(vec![("ptot_ad", ad(&x)), ("d_ptot_dxa", Value::Vec(d_dxa))])
}

/// `do_eos_for_cell(s, k, ierr)`: the per-cell steps the live sweep
/// `micro/cache.rs::eval_raw_microphysics` runs for cell `k`, in its
/// order: the composition moments of `set_basic_vars_with`
/// (`micro.f90:321-324`), then `do_eos`'s `EosZoneContext::eval_cell` and
/// `store_eos_for_cell` (`micro.f90:326-545`). The `fix_Pgas` branch has
/// its own sweep and is not bound.
fn do_eos_for_cell(
    m: &mut StarModel,
    k: usize,
    r: &Record,
) -> Result<Outputs, String> {
    use spyres_star::micro::micro;
    if logical(r, "fix_Pgas")? {
        return Err("no per-cell counterpart for fix_Pgas".into());
    }
    micro::set_cell_composition(m, k).map_err(|e| e.to_string())?;
    let ctx =
        micro::EosZoneContext::new(&m.chem_id).map_err(|e| e.to_string())?;
    let species = m.species;
    let out = ctx
        .eval_cell(
            k,
            &m.xa[k * species..(k + 1) * species],
            m.rho[k],
            m.lnd[k] / LN10,
            m.t[k],
            m.ln_t[k] / LN10,
            &m.eos_config,
        )
        .map_err(|e| e.to_string())?;
    micro::store_eos_for_cell(m, k, &out).map_err(|e| e.to_string())?;
    Ok(Vec::new())
}

/// Exit fields of a routine left out of the comparison on purpose, as
/// `(family, field, reason)`. A written exit field that is neither
/// compared nor listed here makes the call partial, never identical.
/// Empty: no field has been judged safe to leave out.
pub static EXCLUDED: &[(&str, &str, &str)] = &[];

/// Reason exit field `name` of family `fam` is left out on purpose.
#[must_use]
pub fn excluded(fam: &str, name: &str) -> Option<&'static str> {
    EXCLUDED
        .iter()
        .find(|(f, n, _)| *f == fam && *n == name)
        .map(|(_, _, why)| *why)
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
            record_inputs: &[HENYEY_INPUTS],
        })
    };
    match fam {
        // routine_map: do_eos_for_cell -> star_lib.rs::star_do_eos_for_cell,
        // which no case runs; bound to the live sweep's per-cell steps.
        "DO_EOS_FOR_CELL" => model(do_eos_for_cell),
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
        // Live: hydro/momentum.rs get_dptot_face_info and the Riemann
        // solver (hydro/riemann_ad.rs, riemann_eqns.rs).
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
        // Live: hydro/momentum.rs expected_non_hse_terms, the body of the
        // momentum equation's term. Upstream stores dvdt_drag(k) here
        // (hydro_momentum.f90:400,427); the live store follows the momentum
        // equation in hydro/eqns.rs assemble_henyey_system (not under
        // u_flag), so the binding runs it after the call in the same way.
        "EXPECTED_NON_HSE_TERM" => model(|m, k, _| {
            let x = hydro::momentum::expected_non_hse_terms(m, k);
            if !m.controls.u_flag {
                let drag = hydro::momentum::dvdt_drag_value(m, k);
                *m.aux
                    .dvdt_drag
                    .get_mut(k)
                    .ok_or("aux array shorter than nz")? = drag;
            }
            Ok(vec![
                ("other_ad", ad(&x.other_ad)),
                ("accel_ad", ad(&x.accel_ad)),
                ("uq_ad", ad(&x.uq_ad)),
                ("other", Value::Real(x.other_ad.val)),
            ])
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
        // routine_map: do1_density_eqn -> hydro/eqns.rs; live as above.
        "DO1_DENSITY_EQN" => henyey(do1_density_eqn),
        // routine_map: do1_dlnT_dm_eqn -> hydro/temperature.rs
        // try_do1_temperature_eqn; live as above.
        "DO1_DLNT_DM_EQN" => henyey(do1_dlnt_dm_eqn),
        // routine_map: do1_chem_eqns -> hydro/eqns.rs try_do1_chem_eqns;
        // live as above.
        "DO1_CHEM_EQNS" => Some(Binding {
            cells: Cells::Model,
            call: do1_chem_eqns,
            record_inputs: &[HENYEY_INPUTS, CHEM_INPUTS],
        }),
        // routine_map: do1_radius_eqn -> hydro/momentum.rs; live as above.
        "DO1_RADIUS_EQN" => henyey(do1_radius_eqn),
        // routine_map: do1_Riemann_momentum_eqn -> hydro/riemann_eqns.rs
        // try_do1_riemann_momentum_eqn; live as above (u_flag).
        "DO1_RIEMANN_MOMENTUM_EQN" => henyey(do1_riemann_momentum_eqn),
        _ => None,
    }
}
