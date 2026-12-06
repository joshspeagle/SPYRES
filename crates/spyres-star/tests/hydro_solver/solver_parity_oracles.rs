// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 0-ULP oracles and behavioral parity tests for
//! `W2-star-1a` (`#901`, `#620`, `#859`, `#1197`):
//! - `star_bcyclic` (`bcyclic_factor`, `bcyclic_solve`, `DGESVX` with `'N'` / `'E'`)
//! - `solver_support` (`set_solver_vars`, `set_vars_for_solver`, `check1_chem`,
//!   `edit_lnR`, SSE2 `NaN -> 1.0`, `TLIM_BAD_XSUM`, `DECISIONS #43`)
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
use spyres_star::solver::support::{set_solver_vars, set_vars_for_solver};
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
        full.job.clone(),
        full.controls.clone(),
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
fn test_901_set_vars_for_solver_domain_propagation_and_bounds_guard() {
    // 1. Out-of-bounds slices fail loudly with InvalidInput (DECISIONS #43).
    let mut small = StarModel::new(
        2,
        basic_net_chem_ids(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mut short_dx = vec![0.0; 1];
    let err = set_vars_for_solver(&mut small, true, &[0.0; 2], &mut short_dx)
        .expect_err("undersized slices must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // 2. Non-positive rho (underflow to 0.0 when logRho bounds are relaxed),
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
    assert!(model.ln_r[1].is_nan());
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
    model.doing_first_model_of_run = false;
    model.save_start_values().expect("save_start_values");
    spyres_star::record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();
    let call_before = model.solver_call_number;
    let rep =
        solve_henyey_step(&mut model, true, true).expect("DGESVX step passes");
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
        solve_henyey_step(&mut model, true, true).expect("hooks allow success");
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
    let err = solve_henyey_step(&mut m_abort, true, true)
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
    let err_fatal = solve_henyey_step(&mut m_fatal, true, true)
        .expect_err("non-retriable monitor error must abort");
    assert!(!err_fatal.is_retriable());

    // StarExtras runner installation helper installs hooks cleanly.
    let mut m_extras = build_compact_zams(8, StarControls::default());
    install_star_aux_hooks(&HooksExtras, &mut m_extras);
    assert!(m_extras.aux.other_after_solver_setmatrix.is_some());
    let err_hook = solve_henyey_step(&mut m_extras, true, true)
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
    let err_step = solve_henyey_step(&mut m2, true, true)
        .expect_err("stop_for_bad_nums on NaN residual must abort fatally");
    assert!(!err_step.is_retriable());
    assert!(matches!(err_step, StarError::InvalidInput(_)));

    // 3. eval_equations equ NaN check with stop_for_bad_nums = true (`lum_start = NaN`).
    let mut m3 = build_compact_zams(
        8,
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            stop_for_bad_nums: true,
            ..StarControls::default()
        },
    );
    m3.energy_start[0] = f64::NAN;
    let err_equ = solve_henyey_step(&mut m3, true, true).expect_err(
        "stop_for_bad_nums on NaN equation output must abort fatally",
    );
    assert!(!err_equ.is_retriable());
    assert!(matches!(err_equ, StarError::InvalidInput(_)));
    assert_eq!(m3.retry_message, "eval_equations: equ has a bad num");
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
    let err = solve_henyey_step(&mut model, true, true)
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
    base.controls.use_other_momentum = false;
    set_hydro_vars(&mut base, false, false).expect("base hydro_vars");

    let mut default_hook = build_compact_zams(8, StarControls::default());
    default_hook.controls.use_other_momentum = true;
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
