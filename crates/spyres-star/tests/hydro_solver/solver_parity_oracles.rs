// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 0-ULP oracles and behavioral parity tests for
//! `W2-star-1a` (`#901`, `#620`, `#859`, `#1197`):
//! - `star_bcyclic` (`bcyclic_factor`, `bcyclic_solve`, `DGESVX` with `'N'` / `'E'`)
//! - `solver_support` (`set_solver_vars`, `set_vars_for_solver`, `check1_chem`,
//!   `edit_lnR`, SSE2 `NaN -> 1.0`, `TLIM_BAD_XSUM`, `#169`)
//! - `star_solver` (`StarModel` diagnostic fields, `OtherAfterSolverSetmatrix`,
//!   `OtherSolverMonitor`, `stop_for_bad_nums`, `retry_message`, `max_tries == 0`)
//! - `hydro_vars` (`use_other_momentum` inlist, default no-op, custom hook)

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECYER, STANDARD_CGRAV};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_mtx::bcyclic::{
    bcyclic_factor_with_options, bcyclic_solve, BcyclicDgesvxOptions,
};
use spyres_star::evolve::evolve::star_evolve_step_with_extras;
use spyres_star::evolve::timestep::TLIM_BAD_XSUM;
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::vars::set_hydro_vars;
use spyres_star::init::zams::load_zams_model;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{install_star_aux_hooks, StarExtras};
use spyres_star::solver::henyey::solve_henyey_step;
use spyres_star::solver::support::{
    apply_bdomain, force_another_iteration, set_solver_vars,
    set_vars_for_solver,
};
use spyres_star::state::aux_hooks::{
    OtherAfterSolverSetmatrix, OtherAfterSolverSetmatrixHandle,
    OtherSolverMonitor, OtherSolverMonitorHandle, StarModelHook,
    StarModelHookHandle,
};
use spyres_star::state::primary_state::PrimaryStateBuffer;
use spyres_star::{
    StarAdOrder1, StarControls, StarError, StarJobControls, StarModel,
};

const SOLVER_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/solver_oracles/mesa_26_4_1_solver_oracles.tsv"
);

struct TempInlistDir(PathBuf);

impl Drop for TempInlistDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempInlistDir {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spyres_solver_parity_{tag}_{}_{n}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    TempInlistDir(dir)
}

#[derive(Default)]
struct OracleCase {
    ints: HashMap<String, i64>,
    reals: HashMap<String, f64>,
    strs: HashMap<String, String>,
}

fn parse_hex_f64(raw: &str) -> f64 {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| panic!("expected hex float, got {raw:?}"));
    f64::from_bits(
        u64::from_str_radix(hex, 16)
            .unwrap_or_else(|e| panic!("invalid hex bits {raw:?}: {e}")),
    )
}

fn load_oracle_cases() -> HashMap<String, OracleCase> {
    let mut cases: HashMap<String, OracleCase> = HashMap::new();
    for line in SOLVER_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("case_id\t")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        assert_eq!(cols.len(), 6, "unexpected oracle TSV column count: {line}");
        let key = format!("{}:{}", cols[1], cols[2]);
        let entry = cases.entry(cols[0].to_string()).or_default();
        match cols[3] {
            "val" => {
                entry.reals.insert(key, parse_hex_f64(cols[4]));
            }
            "int" => {
                let v = cols[5]
                    .trim()
                    .parse::<i64>()
                    .unwrap_or_else(|e| panic!("bad int {}: {e}", cols[5]));
                entry.ints.insert(key, v);
            }
            "str" => {
                entry
                    .strs
                    .insert(key, cols[5].trim().trim_matches('"').to_string());
            }
            other => panic!("unexpected oracle part {other:?}"),
        }
    }
    cases
}

fn basic_net_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .into_iter()
        .map(|name| {
            cat.get_by_name(name)
                .unwrap_or_else(|| panic!("missing {name}"))
                .chem_id
        })
        .collect()
}

fn build_oracle_solver_model(
    c: &OracleCase,
) -> (StarModel, Vec<f64>, Vec<f64>) {
    let nz = usize::try_from(c.ints["in:nz"]).expect("non-negative nz");
    let nvar = usize::try_from(c.ints["in:nvar"]).expect("non-negative nvar");
    let ctrl = StarControls {
        do_burn: c.ints["in:do_burn"] != 0,
        min_xa_hard_limit: c.reals["in:min_xa_hard_limit"],
        min_xa_hard_limit_for_hight: c.reals["in:min_xa_hard_limit"],
        sum_xa_hard_limit: c.reals["in:sum_xa_hard_limit"],
        sum_xa_hard_limit_for_hight: c.reals["in:sum_xa_hard_limit"],
        hydro_mtx_max_allowed_logt: c.reals["in:hydro_mtx_max_allowed_logT"],
        hydro_mtx_min_allowed_logt: 1.0,
        hydro_mtx_max_allowed_abs_dlogt: 10.0,
        hydro_mtx_max_allowed_logrho: 12.0,
        hydro_mtx_min_allowed_logrho: -30.0,
        hydro_mtx_max_allowed_abs_dlogrho: 10.0,
        min_logt_for_hydro_mtx_max_allowed: 0.0,
        xa_clip_limit: 0.0,
        ..StarControls::default()
    };
    let mut model = StarModel::new(
        nz,
        basic_net_chem_ids(),
        StarJobControls::default(),
        ctrl,
    );
    model.dt = c.reals["in:dt"];
    model.dt_next = model.dt;
    model.dt_old = model.dt;
    model.mstar = M_SUN;
    model.xmstar = M_SUN;
    model.m_center = 0.0;
    model.r_center = 0.0;
    model.l_center = 0.0;
    model.solver_call_number = 1;
    model.aux.solver_iter = 1;

    let mut xh_start = vec![0.0_f64; nz * model.layout.nvar_hydro];
    let mut solver_dx = vec![0.0_f64; nz * nvar];
    let nvar_hydro = model.layout.nvar_hydro;
    let species = model.species;

    for k in 0..nz {
        model.dm[k] = c.reals[&format!("in:dm_{k}")];
        model.dq[k] = c.reals[&format!("in:dq_{k}")];
        model.m_grav[k] = c.reals[&format!("in:m_grav_{k}")];
        model.m[k] = model.m_grav[k];
        model.cgrav[k] = c.reals[&format!("in:cgrav_{k}")];
        model.lnd[k] = c.reals[&format!("in:lnd_start_{k}")];
        model.ln_t[k] = c.reals[&format!("in:lnT_start_{k}")];
        model.ln_r[k] = c.reals[&format!("in:lnR_start_{k}")];
        model.lum[k] = c.reals[&format!("in:lum_start_{k}")];
        model.lnd_start[k] = model.lnd[k];
        model.ln_t_start[k] = model.ln_t[k];
        model.ln_r_start[k] = model.ln_r[k];
        model.lum_start[k] = model.lum[k];
        model.rho[k] = spyres_math::exp(model.lnd[k]);
        model.t[k] = spyres_math::exp(model.ln_t[k]);
        model.r[k] = spyres_math::exp(model.ln_r[k]);

        let hb = k * nvar_hydro;
        xh_start[hb + model.layout.i_lnd] = model.lnd_start[k];
        xh_start[hb + model.layout.i_lnt] = model.ln_t_start[k];
        xh_start[hb + model.layout.i_lnr] = model.ln_r_start[k];
        xh_start[hb + model.layout.i_lum] = model.lum_start[k];

        let sb = k * nvar;
        solver_dx[sb + model.layout.i_lnd] = c.reals[&format!("in:dx_lnd_{k}")];
        solver_dx[sb + model.layout.i_lnt] = c.reals[&format!("in:dx_lnT_{k}")];
        solver_dx[sb + model.layout.i_lnr] = 0.0;
        solver_dx[sb + model.layout.i_lum] = c.reals[&format!("in:dx_lum_{k}")];

        for j in 0..species {
            let flat = k * species + j;
            let xs = c.reals[&format!("in:xa_start_{flat}")];
            model.xa_start[flat] = xs;
            model.xa[flat] = xs;
            solver_dx[sb + nvar_hydro + j] =
                c.reals[&format!("in:dx_xa_{flat}")];
        }
    }
    model.xh.clone_from(&xh_start);
    model.xh_start.clone_from(&xh_start);
    (model, xh_start, solver_dx)
}

fn build_compact_zams(
    nz_target: usize,
    mut controls: StarControls,
) -> StarModel {
    if controls.zbase < 0.0 {
        controls.zbase = 0.02;
    }
    let full = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS model should load");
    let nz = nz_target.max(4).min(full.nz);
    let lnp_min = full.ln_peos[0];
    let lnp_max = full.ln_peos[full.nz - 1];
    let mut bounds = Vec::with_capacity(nz + 1);
    bounds.push(0);
    let mut prev = 0_usize;
    for b in 1..nz {
        let target_lnp = lnp_min
            + f64::from(u32::try_from(b).expect("b fits"))
                * (lnp_max - lnp_min)
                / f64::from(u32::try_from(nz).expect("nz fits"));
        let max_idx = full.nz - (nz - b);
        let idx = (prev + 1..=max_idx)
            .find(|&s| full.ln_peos[s] >= target_lnp)
            .unwrap_or(max_idx)
            .clamp(prev + 1, max_idx);
        bounds.push(idx);
        prev = idx;
    }
    bounds.push(full.nz);

    let mut m = StarModel::new(
        nz,
        full.chem_id.clone(),
        (*full.job).clone(),
        (*full.controls).clone(),
    );
    m.mstar = full.mstar;
    m.mstar_start = full.mstar;
    m.mstar_old = full.mstar;
    m.xmstar = full.xmstar;
    m.r_center = full.r_center;
    m.m_center = full.m_center;
    m.l_center = full.l_center;
    m.dt = 1.0e2 * SECYER;
    m.dt_next = m.dt;
    m.dt_old = m.dt;
    for dst_k in 0..nz {
        let k0 = bounds[dst_k];
        let k1 = bounds[dst_k + 1];
        let dm_tot: f64 = full.dm[k0..k1].iter().sum();
        let vol_sum: f64 = (k0..k1)
            .map(|s| full.dm[s] / spyres_math::exp(full.lnd[s]).max(1.0e-30))
            .sum();
        let lnt_sum: f64 = (k0..k1).map(|s| full.dm[s] * full.ln_t[s]).sum();
        m.dq[dst_k] = full.dq[k0..k1].iter().sum();
        m.lnd[dst_k] = spyres_math::log(dm_tot / vol_sum.max(1.0e-30));
        m.ln_t[dst_k] = lnt_sum / dm_tot.max(1.0e-30);
        m.ln_r[dst_k] = full.ln_r[k0];
        m.lum[dst_k] = full.lum[k0];
        for j in 0..m.species {
            let x_sum: f64 = (k0..k1)
                .map(|s| full.dm[s] * full.xa[s * full.species + j])
                .sum();
            m.xa[dst_k * m.species + j] = x_sum / dm_tot.max(1.0e-30);
        }
    }
    m.sync_mesh_and_pack().expect("sync mesh");
    m.reconstruct_ln_r_from_lnd_and_dm();
    m.finish_init_model().expect("compact init");
    set_hydro_vars(&mut m, false, false).expect("initial set_hydro_vars");
    m.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut m);
    m.save_old_values();
    m
}

#[test]
fn test_star_bcyclic_dgesvx_matches_mesa_26_4_1_zero_ulp() {
    let cases = load_oracle_cases();
    let names = [
        "bcyclic_dgesvx_noequil_nz5_nvar4",
        "bcyclic_dgesvx_equil_nz7_nvar5",
        "bcyclic_dgesvx_equil_nz17_nvar3",
        "bcyclic_dgesvx_nz1_nvar4",
        "bcyclic_lu_nz5_nvar4",
    ];
    with_numerics_mode(NumericsMode::Strict, || {
        for cid in names {
            let c = &cases[cid];
            let nvar = usize::try_from(c.ints["in:nvar"]).expect("nvar");
            let nz = usize::try_from(c.ints["in:nz"]).expect("nz");
            let opts = BcyclicDgesvxOptions {
                use_dgesvx: c.ints["in:use_dgesvx"] != 0,
                use_equilibration: c.ints["in:use_equilibration"] != 0,
                report_min_rcond: c.ints["in:report_min_rcond"] != 0,
            };
            let nblk = nz * nvar * nvar;
            let neq = nz * nvar;
            let lblk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:lblk_{i}")])
                .collect();
            let dblk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:dblk_{i}")])
                .collect();
            let ublk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:ublk_{i}")])
                .collect();
            let rhs1: Vec<f64> =
                (0..neq).map(|i| c.reals[&format!("in:rhs1_{i}")]).collect();
            let rhs2: Vec<f64> =
                (0..neq).map(|i| c.reals[&format!("in:rhs2_{i}")]).collect();
            let factor = bcyclic_factor_with_options(
                nvar, nz, &lblk, &dblk, &ublk, false, opts,
            )
            .unwrap_or_else(|e| panic!("{cid} factor: {e}"));
            let mut soln1 = rhs1.clone();
            bcyclic_solve(&factor, &mut soln1, false)
                .unwrap_or_else(|e| panic!("{cid} solve1: {e}"));
            let mut soln2 = rhs2.clone();
            bcyclic_solve(&factor, &mut soln2, false)
                .unwrap_or_else(|e| panic!("{cid} solve2: {e}"));
            for i in 0..neq {
                assert_eq!(
                    soln1[i].to_bits(),
                    c.reals[&format!("out:soln1_{i}")].to_bits(),
                    "{cid} soln1[{i}] mismatch"
                );
                assert_eq!(
                    soln2[i].to_bits(),
                    c.reals[&format!("out:soln2_{i}")].to_bits(),
                    "{cid} soln2[{i}] mismatch"
                );
            }
        }
    });
}

#[test]
fn test_set_solver_vars_and_set_vars_for_solver_match_mesa_26_4_1_zero_ulp() {
    let cases = load_oracle_cases();

    with_numerics_mode(NumericsMode::Strict, || {
        // 1. Nominal multi-zone update including check1_chem, edit_lnR, grav, rmid.
        {
            let cid = "set_vars_nominal";
            let c = &cases[cid];
            let (mut model, xh_start, mut solver_dx) =
                build_oracle_solver_model(c);
            set_solver_vars(&mut model, true, &xh_start, &mut solver_dx)
                .expect("nominal set_solver_vars must succeed");
            assert_eq!(model.aux.num_solver_setvars, 1);

            let nz = model.nz;
            let nvar_hydro = model.layout.nvar_hydro;
            let nvar = model.layout.nvar(true);
            for k in 0..nz {
                assert_eq!(
                    model.lnd[k].to_bits(),
                    c.reals[&format!("out:lnd_{k}")].to_bits()
                );
                assert_eq!(
                    model.rho[k].to_bits(),
                    c.reals[&format!("out:rho_{k}")].to_bits()
                );
                assert_eq!(
                    model.ln_t[k].to_bits(),
                    c.reals[&format!("out:lnT_{k}")].to_bits()
                );
                assert_eq!(
                    model.t[k].to_bits(),
                    c.reals[&format!("out:T_{k}")].to_bits()
                );
                assert_eq!(
                    model.ln_r[k].to_bits(),
                    c.reals[&format!("out:lnR_{k}")].to_bits()
                );
                assert_eq!(
                    model.r[k].to_bits(),
                    c.reals[&format!("out:r_{k}")].to_bits()
                );
                assert_eq!(
                    model.lum[k].to_bits(),
                    c.reals[&format!("out:L_{k}")].to_bits()
                );
                assert_eq!(
                    model.grav[k].to_bits(),
                    c.reals[&format!("out:grav_{k}")].to_bits()
                );
                assert_eq!(
                    model.rmid[k].to_bits(),
                    c.reals[&format!("out:rmid_{k}")].to_bits()
                );
                assert_eq!(
                    solver_dx[k * nvar + model.layout.i_lnr].to_bits(),
                    c.reals[&format!("out:dx_lnR_{k}")].to_bits()
                );
                assert_eq!(
                    model.aux.dxh_lnd[k].to_bits(),
                    c.reals[&format!("out:dxh_lnd_{k}")].to_bits()
                );
                assert_eq!(
                    model.aux.dxh_lnt[k].to_bits(),
                    c.reals[&format!("out:dxh_lnT_{k}")].to_bits()
                );
                assert_eq!(
                    model.aux.dxh_lnr[k].to_bits(),
                    c.reals[&format!("out:dxh_lnR_{k}")].to_bits()
                );
                assert_eq!(
                    model.xh[k * nvar_hydro + model.layout.i_lnr].to_bits(),
                    model.ln_r[k].to_bits()
                );
                for j in 0..model.species {
                    let flat = k * model.species + j;
                    assert_eq!(
                        model.xa[flat].to_bits(),
                        c.reals[&format!("out:xa_{flat}")].to_bits(),
                        "{cid} xa[{flat}] mismatch"
                    );
                }
            }
        }

        // 2. NaN mass fraction clamped to 1.0 (SSE2 minsd+maxsd), sum=1.0 -> Ok.
        {
            let cid = "set_vars_xa_nan_ok";
            let c = &cases[cid];
            let (mut model, xh_start, mut solver_dx) =
                build_oracle_solver_model(c);
            set_vars_for_solver(&mut model, true, &xh_start, &mut solver_dx)
                .expect(
                    "NaN clamped to 1.0 with zero other species sums to 1.0",
                );
            for flat in 0..(model.nz * model.species) {
                assert_eq!(
                    model.xa[flat].to_bits(),
                    c.reals[&format!("out:xa_{flat}")].to_bits(),
                    "{cid} xa[{flat}]"
                );
            }
            for k in 0..model.nz {
                assert_eq!(
                    model.ln_r[k].to_bits(),
                    c.reals[&format!("out:lnR_{k}")].to_bits()
                );
            }
        }

        // 3. NaN -> 1.0 plus 0.28 gives sum_xa = 1.28 -> TLIM_BAD_XSUM.
        {
            let cid = "set_vars_xa_nan_bad_xsum";
            let c = &cases[cid];
            let (mut model, xh_start, mut solver_dx) =
                build_oracle_solver_model(c);
            let err =
                set_solver_vars(&mut model, true, &xh_start, &mut solver_dx)
                    .expect_err("bad sum_xa must fail");
            assert!(matches!(err, StarError::ConvergenceFailure(_)));
            assert_eq!(
                model.why_tlim,
                usize::try_from(c.ints["out:why_Tlim"]).expect("why_tlim")
            );
            assert_eq!(model.why_tlim, TLIM_BAD_XSUM);
            assert_eq!(model.retry_message, c.strs["out:retry_message"]);
            for flat in 0..(model.nz * model.species) {
                assert_eq!(
                    model.xa[flat].to_bits(),
                    c.reals[&format!("out:xa_{flat}")].to_bits()
                );
            }
        }

        // 4. `hydro_mtx_max_allowed_logT` failure still stores lnT, T, dxh_lnT.
        {
            let cid = "set_vars_hydro_logt_bound";
            let c = &cases[cid];
            let (mut model, xh_start, mut solver_dx) =
                build_oracle_solver_model(c);
            let err = set_vars_for_solver(
                &mut model,
                true,
                &xh_start,
                &mut solver_dx,
            )
            .expect_err("exceeding max logT must fail");
            assert!(matches!(err, StarError::ConvergenceFailure(_)));
            assert_eq!(model.ln_t[2].to_bits(), c.reals["out:lnT_2"].to_bits());
            assert_eq!(model.t[2].to_bits(), c.reals["out:T_2"].to_bits());
            assert_eq!(
                model.aux.dxh_lnt[2].to_bits(),
                c.reals["out:dxh_lnT_2"].to_bits()
            );
        }
    });
}

#[test]
fn test_901_set_vars_for_solver_domain_propagation() {
    // Non-positive rho (underflow to 0.0 when logRho bounds are relaxed),
    // negative `vol00` (`r_center = -1.0`), and underflowed `r = 0.0` follow
    // upstream IEEE propagation without artificial <= 0 errors (#901).
    let ctrl = StarControls {
        hydro_mtx_min_allowed_logt: -1.0e99,
        hydro_mtx_max_allowed_logt: 1.0e99,
        hydro_mtx_min_allowed_logrho: -1.0e99,
        hydro_mtx_max_allowed_logrho: 1.0e99,
        min_logt_for_hydro_mtx_max_allowed: 1.0e99,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    model.dm = vec![1.0e30, 1.0e30];
    model.m_grav = vec![M_SUN, 0.5 * M_SUN];
    model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
    let nvar_hydro = model.layout.nvar_hydro;
    let mut xh_start = vec![0.0; 2 * nvar_hydro];
    for k in 0..2 {
        xh_start[k * nvar_hydro + model.layout.i_lnd] = -800.0;
        xh_start[k * nvar_hydro + model.layout.i_lnr] = -800.0;
        xh_start[k * nvar_hydro + model.layout.i_lnt] = 15.0;
        xh_start[k * nvar_hydro + model.layout.i_lum] = 1.0e33;
    }
    let mut solver_dx = vec![0.0; 2 * model.layout.nvar(false)];
    set_vars_for_solver(&mut model, false, &xh_start, &mut solver_dx)
        .expect("underflowed finite rho=0 propagates as Inf in edit_lnR");
    assert_eq!(model.rho[0], 0.0);
    assert!(model.ln_r[0].is_infinite() && model.ln_r[0].is_sign_positive());

    // Negative vol00 propagates NaN through log(negative) without spurious guard.
    model.r_center = -1.0e10;
    solver_dx.fill(0.0);
    for k in 0..2 {
        xh_start[k * nvar_hydro + model.layout.i_lnd] = 10.0;
    }
    set_vars_for_solver(&mut model, false, &xh_start, &mut solver_dx)
        .expect("negative vol00 propagates NaN in edit_lnR as upstream does");
    assert_eq!(model.ln_r[1].to_bits(), 0xFFF8_0000_0000_0000);
}

#[test]
fn test_620_controls_inlist_parsing_and_case_insensitivity() {
    let dir = make_temp_dir("inlist_620");
    let inlist_path = dir.0.join("inlist");
    fs::write(
        &inlist_path,
        "\
&controls
    stop_for_bad_nums = .true.
    use_dgesvx_in_bcyclic = .true.
    use_equilibration_in_dgesvx = .true.
    report_min_rcond_from_dgesxv = .true.
    use_other_solver_monitor = .true.
    use_other_momentum = .true.
/
",
    )
    .expect("write inlist");

    let bundle = InlistBundle::from_file_in_case_dir(&dir.0, "inlist")
        .expect("parse inlist controls");
    assert_eq!(bundle.validation_report.unsupported_controls, Vec::new());
    assert_eq!(bundle.validation_report.unknown_controls, Vec::new());
    assert!(bundle.controls.stop_for_bad_nums);
    assert!(bundle.controls.use_dgesvx_in_bcyclic);
    assert!(bundle.controls.use_equilibration_in_dgesvx);
    assert!(bundle.controls.report_min_rcond_from_dgesxv);
    assert!(bundle.controls.use_other_solver_monitor);
    assert!(bundle.controls.use_other_momentum);
}

#[test]
fn test_620_solve_henyey_step_dgesvx_model_fields_and_restore() {
    let ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        use_dgesvx_in_bcyclic: true,
        use_equilibration_in_dgesvx: true,
        report_min_rcond_from_dgesxv: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("1 Msun ZAMS model loads cleanly");
    // A built star has `dt = 0` (`star/private/init.f90:896`); the solve
    // takes `dt = dt_next` as the step driver would.
    model.dt = model.dt_next;
    model.doing_first_model_of_run = false;
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();
    let call_before = model.solver_call_number;
    let rep =
        solve_henyey_step(&mut model, true).expect("DGESVX step passes");
    assert!(rep.converged);
    assert!(model.solver_call_number > call_before);
    assert_eq!(model.solver_adjust_iter, 0);
    assert_eq!(model.residual_norm.to_bits(), rep.residual_norm.to_bits());
    assert_eq!(model.max_residual.to_bits(), rep.max_residual.to_bits());

    model.solver_adjust_iter = 7;
    model.retry_message = String::from("stale message");
    let snap = PrimaryStateBuffer::from_model(&model);
    assert_eq!(model.retry_message, "stale message");
    snap.restore_into(&mut model).expect("restore_into");
    assert_eq!(model.solver_adjust_iter, 0);
    assert_eq!(model.retry_message, "");
}

struct RecordingSetmatrixHook {
    calls: Arc<AtomicUsize>,
    poison_equ: bool,
    fatal_err: bool,
}

struct HooksExtras;

impl StarExtras for HooksExtras {
    fn other_after_solver_setmatrix_handle(
        &self,
    ) -> Option<OtherAfterSolverSetmatrixHandle> {
        Some(OtherAfterSolverSetmatrixHandle::new(
            RecordingSetmatrixHook {
                calls: Arc::new(AtomicUsize::new(0)),
                poison_equ: false,
                fatal_err: true,
            },
        ))
    }
}

impl OtherAfterSolverSetmatrix for RecordingSetmatrixHook {
    fn call(
        &self,
        _model: &mut StarModel,
        sys: &mut HenyeySystem,
    ) -> Result<(), StarError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fatal_err {
            return Err(StarError::InvalidInput(String::from(
                "setmatrix fatal abort",
            )));
        }
        if self.poison_equ && !sys.equ.is_empty() {
            sys.equ[0] = f64::NAN;
        }
        Ok(())
    }
}

struct RecordingSolverMonitor {
    calls: Arc<AtomicUsize>,
    abort_mode: Option<bool>, // Some(true) -> fatal InvalidInput, Some(false) -> retriable
}

impl OtherSolverMonitor for RecordingSolverMonitor {
    fn call(
        &self,
        _model: &mut StarModel,
        _iter: usize,
        _passed_tol_tests: bool,
        _correction_norm: f64,
        _max_correction: f64,
        _residual_norm: f64,
        _max_residual: f64,
    ) -> Result<(), StarError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match self.abort_mode {
            Some(true) => Err(StarError::InvalidInput(String::from(
                "monitor fatal abort",
            ))),
            Some(false) => {
                Err(StarError::ConvergenceFailure(String::from("monitor stop")))
            }
            None => Ok(()),
        }
    }
}

#[test]
fn test_620_other_after_solver_setmatrix_and_other_solver_monitor_hooks() {
    let setmatrix_calls = Arc::new(AtomicUsize::new(0));
    let monitor_calls = Arc::new(AtomicUsize::new(0));

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_other_solver_monitor: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    // A built star has `dt = 0` (`star/private/init.f90:896`); the solve
    // takes `dt = dt_next` as the step driver would.
    model.dt = model.dt_next;
    model.doing_first_model_of_run = false;
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();
    model.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(RecordingSetmatrixHook {
            calls: Arc::clone(&setmatrix_calls),
            poison_equ: false,
            fatal_err: false,
        }),
    );
    model.aux.other_solver_monitor =
        Some(OtherSolverMonitorHandle::new(RecordingSolverMonitor {
            calls: Arc::clone(&monitor_calls),
            abort_mode: None,
        }));
    let rep =
        solve_henyey_step(&mut model, true).expect("hooks allow success");
    assert!(rep.converged);
    assert!(setmatrix_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(monitor_calls.load(Ordering::Relaxed), rep.iterations);

    // Retriable error from other_solver_monitor sets retry_message via oops.
    let mut m_abort = build_compact_zams(
        10,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_other_solver_monitor: true,
            ..StarControls::default()
        },
    );
    m_abort.aux.other_solver_monitor =
        Some(OtherSolverMonitorHandle::new(RecordingSolverMonitor {
            calls: Arc::new(AtomicUsize::new(0)),
            abort_mode: Some(false),
        }));
    let err = solve_henyey_step(&mut m_abort, true)
        .expect_err("monitor retriable failure aborts step");
    assert!(matches!(err, StarError::StepFailure(_)));
    assert_eq!(
        m_abort.retry_message,
        "other_solver_monitor -- give up in solver"
    );

    // Non-retriable error from monitor aborts immediately without StepFailure.
    let mut m_fatal = build_compact_zams(
        10,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_other_solver_monitor: true,
            ..StarControls::default()
        },
    );
    m_fatal.aux.other_solver_monitor =
        Some(OtherSolverMonitorHandle::new(RecordingSolverMonitor {
            calls: Arc::new(AtomicUsize::new(0)),
            abort_mode: Some(true),
        }));
    let err_fatal = solve_henyey_step(&mut m_fatal, true)
        .expect_err("non-retriable monitor error must abort");
    assert!(!err_fatal.is_retriable());

    // StarExtras runner installation helper installs hooks cleanly.
    let mut m_extras = build_compact_zams(8, StarControls::default());
    install_star_aux_hooks(&HooksExtras, &mut m_extras);
    assert!(m_extras.aux.other_after_solver_setmatrix.is_some());
    let err_hook = solve_henyey_step(&mut m_extras, true)
        .expect_err("fatal setmatrix hook aborts solve");
    assert!(!err_hook.is_retriable());
}

#[test]
fn test_620_stop_for_bad_nums_fatal_aborts_every_solver_site() {
    // 1. set_vars_for_solver NaN with stop_for_bad_nums = true.
    let mut m1 = StarModel::new(
        2,
        basic_net_chem_ids(),
        StarJobControls::default(),
        StarControls {
            stop_for_bad_nums: true,
            ..StarControls::default()
        },
    );
    let nvar_hydro = m1.layout.nvar_hydro;
    let nvar = m1.layout.nvar(true);
    let mut xh_start = vec![0.0; 2 * nvar_hydro];
    for k in 0..2 {
        xh_start[k * nvar_hydro + m1.layout.i_lnd] = -2.0;
        xh_start[k * nvar_hydro + m1.layout.i_lnr] = 24.0;
        xh_start[k * nvar_hydro + m1.layout.i_lnt] = 15.0;
        xh_start[k * nvar_hydro + m1.layout.i_lum] = 1.0e33;
    }
    let mut solver_dx = vec![0.0; 2 * nvar];
    solver_dx[m1.layout.i_lnt] = f64::NAN;
    let err_vars =
        set_vars_for_solver(&mut m1, true, &xh_start, &mut solver_dx)
            .expect_err("stop_for_bad_nums on NaN lnT must abort fatally");
    assert!(!err_vars.is_retriable());
    assert!(matches!(err_vars, StarError::InvalidInput(_)));

    // 2. sizequ / do_solver_equations NaN residual check with stop_for_bad_nums = true.
    let mut m2 = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: true,
            ..StarControls::default()
        },
    );
    m2.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(RecordingSetmatrixHook {
            calls: Arc::new(AtomicUsize::new(0)),
            poison_equ: true,
            fatal_err: false,
        }),
    );
    // The hook poisons `equ` after `eval_equations`' own check. With
    // `do_burn .or. do_mix`, `sizequ` returns `ierr = 1` without
    // `mesa_error` (`star/private/solver_support.f90:227-230`), and the
    // first call fails the solve (`star/private/star_solver.f90:274-280`).
    let err_step = solve_henyey_step(&mut m2, true)
        .expect_err("sizequ ierr fails the solve");
    assert!(err_step.is_retriable());
    assert!(matches!(err_step, StarError::StepFailure(_)));

    // 3. eval_equations equ NaN check with stop_for_bad_nums = true.
    // `lum_start` is unread under default hydrostatic controls (`hydro_energy.f90:136-152`),
    // whereas `non_nuc_neu_start` enters `setup_sources_and_others` (`:240-245`) without
    // contaminating `set_energy_eqn_scal` or `check_dequ` composition partials, exercising
    // `eval_equations: equ has a bad num`.
    let mut m3 = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: true,
            ..StarControls::default()
        },
    );
    m3.non_nuc_neu_start[0] = f64::NAN;
    let err_equ = solve_henyey_step(&mut m3, true).expect_err(
        "stop_for_bad_nums on NaN equation output must abort fatally",
    );
    assert!(!err_equ.is_retriable());
    assert!(matches!(err_equ, StarError::InvalidInput(_)));
    assert_eq!(m3.retry_message, "eval_equations: equ has a bad num");

    // 4. get1_energy_eqn::check_dequ (`hydro_energy.f90:476, 538-547`) with stop_for_bad_nums = true.
    let mut m4 = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: true,
            ..StarControls::default()
        },
    );
    m4.energy_start[0] = f64::NAN;
    let err_dequ = solve_henyey_step(&mut m4, true).expect_err(
        "stop_for_bad_nums on NaN energy partial in check_dequ must abort fatally",
    );
    assert!(!err_dequ.is_retriable());
    assert!(matches!(err_dequ, StarError::InvalidInput(_)));
    assert!(err_dequ.to_string().contains("get1_energy_eqn"));
}

#[test]
fn test_620_retry_message_and_max_tries_zero() {
    let mut model = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            max_tries1: 0,
            solver_max_tries_before_reject: 0,
            tol_residual_norm1: 1.0e-30,
            tol_max_residual1: 1.0e-30,
            ..StarControls::default()
        },
    );
    let err = solve_henyey_step(&mut model, true)
        .expect_err("max_tries = 0 must not converge");
    assert!(matches!(err, StarError::StepFailure(_)));
    assert!(
        model.retry_message.ends_with("-- give up in solver"),
        "expected oops suffix, got {:?}",
        model.retry_message
    );
}

#[test]
fn test_859_other_momentum_inlist_default_bit_identical_and_custom_hook() {
    struct CustomMomentumHook {
        calls: Arc<AtomicUsize>,
    }
    impl StarModelHook for CustomMomentumHook {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            for k in 0..model.nz {
                model.aux.extra_grav[k] = StarAdOrder1::constant(-42.5);
            }
            Ok(())
        }
    }
    struct MomentumExtras {
        calls: Arc<AtomicUsize>,
    }
    impl StarExtras for MomentumExtras {
        fn other_momentum_handle(&self) -> Option<StarModelHookHandle> {
            Some(StarModelHookHandle::new(CustomMomentumHook {
                calls: Arc::clone(&self.calls),
            }))
        }
    }

    let mut base = build_compact_zams(8, StarControls::default());
    base.override_controls_with("test:solver_parity_oracles", "test setup", |__cfg| {
        __cfg.use_other_momentum = false;
    }).unwrap();
    set_hydro_vars(&mut base, false, false).expect("base hydro_vars");

    let mut default_hook = build_compact_zams(8, StarControls::default());
    default_hook.override_controls_with("test:solver_parity_oracles", "test setup", |__cfg| {
        __cfg.use_other_momentum = true;
    }).unwrap();
    set_hydro_vars(&mut default_hook, false, false)
        .expect("default no-op other_momentum succeeds");
    for k in 0..base.nz {
        assert_eq!(
            base.aux.extra_grav[k].val.to_bits(),
            default_hook.aux.extra_grav[k].val.to_bits()
        );
        assert_eq!(base.peos[k].to_bits(), default_hook.peos[k].to_bits());
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let mut custom = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_other_momentum: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS for other_momentum");
    custom.doing_first_model_of_run = false;
    let mut extras = MomentumExtras {
        calls: Arc::clone(&calls),
    };
    install_star_aux_hooks(&extras, &mut custom);
    star_evolve_step_with_extras(&mut custom, true, false, true, &mut extras)
        .expect("evolve step with custom other_momentum succeeds");
    assert!(calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(
        custom.aux.extra_grav[0].val.to_bits(),
        (-42.5_f64).to_bits()
    );
}

#[test]
fn test_901_alpha_rti_nan_and_neg_zero_parity() {
    // `#1148`: `alpha_RTI` `max(0d0, x)` compiles to
    // `pxor xmm0; maxsd mem(x), xmm0` (`solver_support.f90:1259`), preserving
    // `NaN` (`-> bad num`) and `-0.0` (`0x8000_0000_0000_0000`).
    let mut ctrl = StarControls {
        rti_flag: true,
        hydro_mtx_min_allowed_logt: -1.0e99,
        hydro_mtx_max_allowed_logt: 1.0e99,
        hydro_mtx_min_allowed_logrho: -1.0e99,
        hydro_mtx_max_allowed_logrho: 1.0e99,
        min_logt_for_hydro_mtx_max_allowed: 1.0e99,
        ..StarControls::default()
    };
    let make_rti_inputs = |m: &mut StarModel| -> (Vec<f64>, Vec<f64>) {
        m.dm = vec![1.0e30, 1.0e30];
        m.m_grav = vec![M_SUN, 0.5 * M_SUN];
        m.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
        m.r_center = 1.0e8;
        let nvar_hydro = m.layout.nvar_hydro;
        let mut xh_start = vec![0.0; 2 * nvar_hydro];
        for k in 0..2 {
            xh_start[k * nvar_hydro + m.layout.i_lnd] = 0.0;
            xh_start[k * nvar_hydro + m.layout.i_lnr] = 24.0;
            xh_start[k * nvar_hydro + m.layout.i_lnt] = 15.0;
            xh_start[k * nvar_hydro + m.layout.i_lum] = 1.0e33;
        }
        let solver_dx = vec![0.0; 2 * m.layout.nvar(false)];
        (xh_start, solver_dx)
    };

    // `-0.0` stays `-0.0`.
    let mut m_neg0 =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl.clone());
    let ia = m_neg0
        .layout
        .i_alpha_rti
        .expect("rti_flag sets i_alpha_rti");
    let (mut xh_start, mut solver_dx) = make_rti_inputs(&mut m_neg0);
    // In IEEE-754 arithmetic, `-0.0 + (+0.0) = +0.0`, so both `xh_start` and
    // `solver_dx` must carry `-0.0` for `xh = xh_start + solver_dx` to be `-0.0`.
    xh_start[ia] = -0.0_f64;
    solver_dx[ia] = -0.0_f64;
    set_vars_for_solver(&mut m_neg0, false, &xh_start, &mut solver_dx)
        .expect("-0.0 alpha_RTI succeeds");
    assert_eq!(
        m_neg0.aux.alpha_rti_xh[0].to_bits(),
        (-0.0_f64).to_bits(),
        "xh must carry -0.0 into alpha_RTI"
    );
    assert_eq!(
        m_neg0.aux.alpha_rti[0].to_bits(),
        (-0.0_f64).to_bits(),
        "-0.0 must remain -0.0 under pxor xmm0; maxsd mem(x), xmm0"
    );

    // `NaN` stays `NaN` and triggers bad-number rejection (retriable when false).
    let mut m_nan =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl.clone());
    let (mut xh_nan, mut dx_nan) = make_rti_inputs(&mut m_nan);
    xh_nan[ia] = f64::from_bits(0x7FF8_0000_0000_0000);
    let err_retriable =
        set_vars_for_solver(&mut m_nan, false, &xh_nan, &mut dx_nan)
            .expect_err("NaN alpha_RTI must not collapse to 0.0");
    assert!(matches!(err_retriable, StarError::ConvergenceFailure(_)));
    assert_eq!(m_nan.aux.alpha_rti[0].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(m_nan.retry_message, "bad num for alpha_RTI");

    // With `stop_for_bad_nums = true`, `NaN alpha_RTI` aborts fatally.
    ctrl.stop_for_bad_nums = true;
    let mut m_fatal =
        StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    let (mut xh_fatal, mut dx_fatal) = make_rti_inputs(&mut m_fatal);
    xh_fatal[ia] = f64::NAN;
    let err_fatal =
        set_vars_for_solver(&mut m_fatal, false, &xh_fatal, &mut dx_fatal)
            .expect_err("stop_for_bad_nums + NaN alpha_RTI must abort fatally");
    assert!(!err_fatal.is_retriable());
    assert!(matches!(err_fatal, StarError::InvalidInput(_)));
}

#[derive(Clone, Copy)]
enum MatrixPoisonMode {
    SingularZeroBlock,
    IllConditionedRcond,
}

struct MatrixPoisonHook {
    mode: MatrixPoisonMode,
}

impl OtherAfterSolverSetmatrix for MatrixPoisonHook {
    fn call(
        &self,
        _model: &mut StarModel,
        sys: &mut HenyeySystem,
    ) -> Result<(), StarError> {
        let blk_sz = sys.nvar * sys.nvar;
        match self.mode {
            MatrixPoisonMode::SingularZeroBlock => {
                sys.lblk[..blk_sz].fill(0.0);
                sys.dblk[..blk_sz].fill(0.0);
                sys.ublk[..blk_sz].fill(0.0);
            }
            MatrixPoisonMode::IllConditionedRcond => {
                sys.lblk[..blk_sz].fill(0.0);
                sys.dblk[..blk_sz].fill(0.0);
                sys.ublk[..blk_sz].fill(0.0);
                for i in 0..sys.nvar {
                    sys.dblk[i * sys.nvar + i] = 1.0;
                }
                if sys.nvar >= 2 {
                    sys.dblk[0] = 1.0;
                    sys.dblk[1] = 1.0;
                    sys.dblk[sys.nvar] = 1.0;
                    sys.dblk[sys.nvar + 1] = 1.0 + f64::EPSILON;
                }
            }
        }
        Ok(())
    }
}

#[test]
fn test_620_singular_dgesvx_factor_fatal_and_lu_bad_matrix_retry_message() {
    // 1. Exact singular block under `use_dgesvx_in_bcyclic = true`:
    //    `star_bcyclic.f90:654-657` calls `mesa_error` (non-retriable fatal).
    let mut m_dgesvx = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_dgesvx_in_bcyclic: true,
            ..StarControls::default()
        },
    );
    m_dgesvx.aux.other_after_solver_setmatrix =
        Some(OtherAfterSolverSetmatrixHandle::new(MatrixPoisonHook {
            mode: MatrixPoisonMode::SingularZeroBlock,
        }));
    let err_fatal = solve_henyey_step(&mut m_dgesvx, true)
        .expect_err("singular DGESVX factor must fail fatally");
    assert!(!err_fatal.is_retriable());
    assert!(matches!(err_fatal, StarError::InvalidInput(_)));

    // 2. Exact singular block under standard LU (`use_dgesvx_in_bcyclic = false`):
    //    retriable StepFailure with upstream `info N   bad_matrix -- give up in solver`
    //    (`star_solver.f90:347`). `my_getf2` resets `info = 0` at the top of
    //    every column (`mtx/public/mtx_solve_routines.inc:12-13`), so an
    //    all-zero block reports the last column, `info = nvar`, not the first.
    let mut m_lu = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_dgesvx_in_bcyclic: false,
            ..StarControls::default()
        },
    );
    m_lu.aux.other_after_solver_setmatrix =
        Some(OtherAfterSolverSetmatrixHandle::new(MatrixPoisonHook {
            mode: MatrixPoisonMode::SingularZeroBlock,
        }));
    let err_lu = solve_henyey_step(&mut m_lu, true)
        .expect_err("singular LU factor must be retriable StepFailure");
    assert!(err_lu.is_retriable());
    assert!(matches!(err_lu, StarError::StepFailure(_)));
    assert_eq!(m_lu.layout.nvar_total, 12);
    assert_eq!(
        m_lu.retry_message,
        "info   12   bad_matrix -- give up in solver"
    );

    // 3. Ill-conditioned (`rcond < eps`) under `use_dgesvx_in_bcyclic = true`:
    //    factor succeeds (`ierr = 0`), solve hits `info = nvar + 1` (retriable).
    let mut m_rcond = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            use_dgesvx_in_bcyclic: true,
            use_equilibration_in_dgesvx: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    // A built star has `dt = 0` (`star/private/init.f90:896`); the solve
    // takes `dt = dt_next` as the step driver would.
    m_rcond.dt = m_rcond.dt_next;
    m_rcond.doing_first_model_of_run = false;
    m_rcond.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut m_rcond);
    m_rcond.save_old_values();
    m_rcond.aux.other_after_solver_setmatrix =
        Some(OtherAfterSolverSetmatrixHandle::new(MatrixPoisonHook {
            mode: MatrixPoisonMode::IllConditionedRcond,
        }));
    let err_rcond = solve_henyey_step(&mut m_rcond, true).expect_err(
        "ill-conditioned DGESVX solve must be retriable StepFailure",
    );
    assert!(err_rcond.is_retriable(), "unexpected error: {err_rcond:?}");
    assert!(matches!(err_rcond, StarError::StepFailure(_)));
    let nvar = m_rcond.layout.nvar(true);
    let want_rcond_msg =
        format!("info{:>5}   bad_matrix -- give up in solver", nvar + 1);
    assert_eq!(m_rcond.retry_message, want_rcond_msg);
}

#[derive(Clone, Copy)]
enum ScriptedSetmatrixFault {
    PoisonCall1,
    PoisonEquAfterCall1,
    FailEvalAfterCall1,
}

struct ScriptedSetmatrixHook {
    calls: AtomicUsize,
    mode: ScriptedSetmatrixFault,
}

impl OtherAfterSolverSetmatrix for ScriptedSetmatrixHook {
    fn call(
        &self,
        _model: &mut StarModel,
        sys: &mut HenyeySystem,
    ) -> Result<(), StarError> {
        let c = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        match self.mode {
            ScriptedSetmatrixFault::PoisonCall1 => {
                if c == 1 && !sys.equ.is_empty() {
                    sys.equ[0] = f64::NAN;
                }
                Ok(())
            }
            ScriptedSetmatrixFault::PoisonEquAfterCall1 => {
                if c >= 2 && !sys.equ.is_empty() {
                    sys.equ[0] = f64::NAN;
                }
                Ok(())
            }
            ScriptedSetmatrixFault::FailEvalAfterCall1 => {
                if c >= 2 {
                    return Err(StarError::ConvergenceFailure(String::from(
                        "eval failure in line search",
                    )));
                }
                Ok(())
            }
        }
    }
}

#[test]
fn test_620_solver_preserves_prior_retry_message_and_residuals_and_upstream_oops_wording(
) {
    // 1. Entry does NOT clear `retry_message` or zero `residual_norm`/`max_residual`
    //    when returning early on initial `sizequ` (`evolve.f90:312`, `star_solver.f90:487-488`).
    let mut m_keep = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: false,
            ..StarControls::default()
        },
    );
    m_keep.retry_message = String::from("prior_step_message");
    m_keep.residual_norm = 12.25;
    m_keep.max_residual = 34.75;
    m_keep.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(ScriptedSetmatrixHook {
            calls: AtomicUsize::new(0),
            mode: ScriptedSetmatrixFault::PoisonCall1,
        }),
    );
    let err_keep = solve_henyey_step(&mut m_keep, true)
        .expect_err("poisoned initial sizequ returns StepFailure");
    assert!(matches!(err_keep, StarError::StepFailure(_)));
    assert_eq!(m_keep.retry_message, "prior_step_message");
    assert_eq!(m_keep.residual_norm.to_bits(), 12.25_f64.to_bits());
    assert_eq!(m_keep.max_residual.to_bits(), 34.75_f64.to_bits());

    // 2. Healthy solve also leaves pre-existing `retry_message` untouched.
    let mut m_ok = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    m_ok.doing_first_model_of_run = false;
    m_ok.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut m_ok);
    m_ok.save_old_values();
    m_ok.retry_message = String::from("preserve_until_evolve");
    solve_henyey_step(&mut m_ok, true).expect("solve succeeds");
    assert_eq!(m_ok.retry_message, "preserve_until_evolve");

    // 3. In-loop `sizequ` `ierr` (`do_burn .or. do_mix`, a bad `equ`) gives
    // `oops('sizequ returned ierr')` (`star/private/star_solver.f90:461-465`).
    let mut m_resid = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: false,
            corr_coeff_limit: 1.0,
            ..StarControls::default()
        },
    );
    m_resid.solver_skip_global_corr_coeff_limit = true;
    m_resid.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(ScriptedSetmatrixHook {
            calls: AtomicUsize::new(0),
            mode: ScriptedSetmatrixFault::PoisonEquAfterCall1,
        }),
    );
    let _ =
        solve_henyey_step(&mut m_resid, true).expect_err("NaN residual");
    assert_eq!(
        m_resid.retry_message,
        "sizequ returned ierr -- give up in solver"
    );

    // 4. `adjust_correction` `eval_f` bad norm sets upstream `equ norm is NaN or other bad num`.
    let mut m_equnorm = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: false,
            corr_coeff_limit: 0.1,
            ..StarControls::default()
        },
    );
    m_equnorm.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(ScriptedSetmatrixHook {
            calls: AtomicUsize::new(0),
            mode: ScriptedSetmatrixFault::PoisonEquAfterCall1,
        }),
    );
    let _ = solve_henyey_step(&mut m_equnorm, true)
        .expect_err("bad eval_f in adjust_correction");
    assert_eq!(
        m_equnorm.retry_message,
        "equ norm is NaN or other bad num -- give up in solver"
    );

    // 5. `adjust_correction` eval_equations error sets upstream `adjust_correction failed in eval_equations`.
    let mut m_adjeq = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            corr_coeff_limit: 0.1,
            ..StarControls::default()
        },
    );
    m_adjeq.model_number = 2;
    m_adjeq.aux.other_after_solver_setmatrix = Some(
        OtherAfterSolverSetmatrixHandle::new(ScriptedSetmatrixHook {
            calls: AtomicUsize::new(0),
            mode: ScriptedSetmatrixFault::FailEvalAfterCall1,
        }),
    );
    let _ = solve_henyey_step(&mut m_adjeq, true)
        .expect_err("eval_equations error in adjust_correction");
    // `write(err_msg,*)` is list-directed, so the message starts with a
    // blank (`star/private/star_solver.f90:826`; MESA SDK gfortran 15.2.0).
    assert_eq!(
        m_adjeq.retry_message,
        " adjust_correction failed in eval_equations -- give up in solver"
    );
}

#[test]
fn test_m4_b2_solver_nan_and_bdomain_operand_order_parity() {
    // 1. `set_vars_for_solver`: explicit comparisons for `w_div_wc` clamp keep
    //    `NaN` intact so `!w_k.is_finite()` triggers bad-number rejection.
    let ctrl = StarControls {
        w_div_wc_flag: true,
        stop_for_bad_nums: false,
        ..StarControls::default()
    };
    let mut m_wc = StarModel::new(2, vec![1], StarJobControls::default(), ctrl);
    m_wc.aux.resize(2, 1);
    m_wc.cgrav = vec![STANDARD_CGRAV; 2];
    m_wc.m = vec![1.0e32, 0.5e32];
    m_wc.m_grav = m_wc.m.clone();
    m_wc.dm = vec![0.5e32, 0.5e32];
    m_wc.r_center = 1.0e8;
    let nvar_hydro = m_wc.layout.nvar_hydro;
    let iwc = m_wc
        .layout
        .i_w_div_wc
        .expect("w_div_wc_flag sets i_w_div_wc");
    let mut xh_start = vec![0.0; 2 * nvar_hydro];
    for k in 0..2 {
        xh_start[k * nvar_hydro + m_wc.layout.i_lnd] = -2.0;
        xh_start[k * nvar_hydro + m_wc.layout.i_lnr] = 24.0;
        xh_start[k * nvar_hydro + m_wc.layout.i_lnt] = 15.0;
        xh_start[k * nvar_hydro + m_wc.layout.i_lum] = 1.0e33;
    }
    let mut solver_dx = vec![0.0; 2 * nvar_hydro];
    solver_dx[iwc] = f64::from_bits(0x7FF8_0000_0000_0000);
    let err_wc =
        set_vars_for_solver(&mut m_wc, false, &xh_start, &mut solver_dx)
            .expect_err("NaN w_div_wc must propagate as bad num");
    assert!(matches!(err_wc, StarError::ConvergenceFailure(_)));
    assert_eq!(m_wc.aux.w_div_wc[0].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(m_wc.retry_message, "bad num for w_div_w_crit_roche");

    // 2. `apply_bdomain`: SSE2 `minsd`/`maxsd` operand order preserves
    //    `*correction_factor` when negative-surface-lum bound is `NaN`, and
    //    `clip_so_non_negative` propagates IEEE division rather than skipping `0`.
    let m_bd = StarModel::new(
        1,
        vec![1],
        StarJobControls::default(),
        StarControls {
            rti_flag: true,
            scale_max_correction_for_negative_surf_lum: true,
            max_frac_for_negative_surf_lum: f64::NAN,
            ..StarControls::default()
        },
    );
    let nh_bd = m_bd.layout.nvar_hydro;
    let mut xh_bd = vec![0.0; nh_bd];
    xh_bd[m_bd.layout.i_lum] = 1.0e33;
    let mut dx_bd = vec![0.0; nh_bd];
    let ia_bd = m_bd.layout.i_alpha_rti.expect("rti slot");
    dx_bd[ia_bd] = -0.5;
    let mut soln_bd = vec![0.0; nh_bd];
    soln_bd[m_bd.layout.i_lum] = -2.0e33;
    soln_bd[ia_bd] = f64::NAN;
    let x_scale_bd = vec![1.0; nh_bd];
    let mut cf_nan_bound = 0.75_f64;
    apply_bdomain(
        &m_bd,
        nh_bd,
        &xh_bd,
        &dx_bd,
        &x_scale_bd,
        &mut soln_bd,
        &mut cf_nan_bound,
    );
    assert_eq!(cf_nan_bound, 0.75);

    let mut cf_zero = 0.0_f64;
    soln_bd[ia_bd] = f64::NAN;
    apply_bdomain(
        &m_bd,
        nh_bd,
        &xh_bd,
        &dx_bd,
        &x_scale_bd,
        &mut soln_bd,
        &mut cf_zero,
    );
    assert!(soln_bd[ia_bd].is_infinite());

    // 3. `force_another_iteration` preserves `lns_0` as `maxsd` `src` operand.
    let mut m_fi = StarModel::new(
        1,
        vec![1],
        StarJobControls::default(),
        StarControls {
            max_num_surf_revisions: 5,
            max_abs_rel_change_surf_lns: 0.1,
            ..StarControls::default()
        },
    );
    m_fi.k_below_just_added = 2;
    m_fi.surf_lns = 1.0;
    m_fi.ln_s = vec![2.0];
    assert!(force_another_iteration(&mut m_fi, 1, 1));
    assert_eq!(m_fi.surf_lns, 2.0);
}
