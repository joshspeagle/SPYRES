// SPDX-License-Identifier: GPL-3.0-or-later
//! `restore_mesh_on_retry`: on every retry `prepare_to_retry` restores the
//! model stored before `do_mesh` (`prev_mesh_*`,
//! `star/private/evolve.f90:1859-1869, 2191-2208`) and runs `normalize_dqs`
//! on `prev_mesh_dq` (`evolve.f90:2202`); `set_current_to_old` then copies it
//! to `dq` and runs `set_qs`, `set_m_and_dm` and `set_dm_bar`
//! (`star/private/evolve_support.f90:185-201`).
//!
//! The expected `dq` is upstream's `normalize_dqs`
//! (`star/private/star_utils.f90:669-709`) evaluated in the test, and the
//! expected `q`, `m`, `dm`, `dm_bar` are upstream's `set_qs`, `set_m_and_dm`
//! and `set_dm_bar` (`star_utils.f90:635-666, 712-752`) on that `dq`. Each
//! fixture scales one `dq` by `1 + 1e-8`, so that `normalize_dqs` changes
//! every cell.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]
// `set_dm_bar` evaluates `0.5*(dm(k-1) + dm(k))` (`star_utils.f90:658`), not
// `f64::midpoint`.
#![allow(clippy::manual_midpoint)]

use spyres_star::evolve::evolve::{
    restore_prev_mesh_dq_on_retry, star_evolve_step,
    star_evolve_step_with_extras,
};
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::{
    load_zams_model, remesh_star_before_step, set_hydro_vars, StarControls,
    StarJobControls, StarModel,
};

/// A `1 Msun` ZAMS model whose first try fails and whose first retry
/// converges (`max_tries1 = solver_max_tries_before_reject = 1`,
/// `max_tries_for_retry = 20`), with one `dq` scaled by `1 + 1e-8`.
fn load_retrying_model(restore_mesh: bool, mesh_delta_coeff: f64) -> StarModel {
    let mut controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        mesh_delta_coeff,
        okay_to_remesh: true,
        max_tries1: 1,
        solver_max_tries_before_reject: 1,
        max_tries_for_retry: 20,
        solver_itermin: 2,
        ..StarControls::default()
    };
    controls.mix_wind.restore_mesh_on_retry = restore_mesh;
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.doing_first_model_of_run = false;
    let k = model.nz / 2;
    model.dq[k] *= 1.0 + 1.0e-8;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// Upstream `normalize_dqs` (`star_utils.f90:669-709`) on `dq` (`len = nz`):
/// sum from the surface to the first largest cell and from the center out,
/// then divide every cell by the total.
fn upstream_normalize_dqs(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    // `maxloc` returns the first maximum.
    let mut midq = 0;
    for k in 1..nz {
        if dq[k] > dq[midq] {
            midq = k;
        }
    }
    let mut dqsum1 = 0.0_f64;
    for &d in &dq[..=midq] {
        dqsum1 += d;
    }
    let mut dqsum2 = 0.0_f64;
    for k in (midq + 1..nz).rev() {
        dqsum2 += dq[k];
    }
    dq.iter().map(|&d| d / (dqsum1 + dqsum2)).collect()
}

/// `q`, `m`, `dm`, `dm_bar` (each `len = nz`) from `dq`, `M_center` and
/// `xmstar` by upstream's formulas, on `set_qs`'s cumulative branch
/// (`star_utils.f90:729-737`).
fn upstream_q_m_dm_dm_bar(
    dq: &[f64],
    m_center: f64,
    xmstar: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = dq.len();
    let mut q = vec![0.0_f64; nz];
    q[0] = 1.0;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
        assert!(
            (0.0..=1.0).contains(&q[k]),
            "fixture must stay on set_qs's cumulative branch (k = {k})"
        );
    }
    let m: Vec<f64> = q.iter().map(|&qk| m_center + qk * xmstar).collect();
    let dm: Vec<f64> = dq.iter().map(|&d| d * xmstar).collect();
    let mut dm_bar = vec![0.0_f64; nz];
    for k in 1..nz - 1 {
        dm_bar[k] = 0.5 * (dm[k - 1] + dm[k]);
    }
    dm_bar[0] = 0.5 * dm[0];
    dm_bar[nz - 1] = 0.5 * dm[nz - 2] + dm[nz - 1];
    (q, m, dm, dm_bar)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn test_prev_mesh_dq_restore_normalizes_dq_then_sets_q_m_dm_dm_bar() {
    let mut model = load_retrying_model(true, 1.0);
    let nz = model.nz;
    let dq = upstream_normalize_dqs(&model.dq[..nz]);
    let (q, m, dm, dm_bar) =
        upstream_q_m_dm_dm_bar(&dq, model.m_center, model.xmstar);
    assert_ne!(bits(&model.dq[..nz]), bits(&dq), "dq must start off unity");

    restore_prev_mesh_dq_on_retry(&mut model).expect("normalize_dqs");

    assert_eq!(bits(&model.dq[..nz]), bits(&dq));
    assert_eq!(bits(&model.q[..nz]), bits(&q));
    assert_eq!(bits(&model.m[..nz]), bits(&m));
    assert_eq!(bits(&model.dm[..nz]), bits(&dm));
    assert_eq!(bits(&model.dm_bar[..nz]), bits(&dm_bar));
}

#[test]
fn test_prev_mesh_dq_restore_with_nonpositive_dq_returns_error() {
    let mut model = load_retrying_model(true, 1.0);
    model.dq[3] = 0.0;
    assert!(restore_prev_mesh_dq_on_retry(&mut model).is_err());
}

#[test]
fn test_retry_without_remesh_and_restore_mesh_on_retry_normalizes_old_dq() {
    for restore_mesh in [false, true] {
        let mut model = load_retrying_model(restore_mesh, 1.0);
        let nz = model.nz;
        let dq_start = model.dq[..nz].to_vec();
        let rep = star_evolve_step(&mut model, false, false, true)
            .expect("the first retry converges");
        assert_eq!(rep.retries, 1);
        assert_eq!(model.nz, nz);
        let expected = if restore_mesh {
            upstream_normalize_dqs(&dq_start)
        } else {
            dq_start
        };
        assert_eq!(
            bits(&model.dq[..nz]),
            bits(&expected),
            "restore_mesh_on_retry = {restore_mesh}"
        );
    }
}

#[test]
fn test_retry_after_split_restores_pre_remesh_mesh_with_normalized_dq() {
    let mut model = load_retrying_model(true, 0.25);
    let nz = model.nz;
    let dq_start = model.dq[..nz].to_vec();
    let rep = star_evolve_step(&mut model, true, false, true)
        .expect("the first retry converges");
    assert_eq!(rep.retries, 1);
    assert_eq!(model.nz, nz, "the retry restores the pre-remesh mesh");
    assert_eq!(
        bits(&model.dq[..nz]),
        bits(&upstream_normalize_dqs(&dq_start))
    );
}

#[test]
fn test_remesh_without_split_or_merge_keeps_pre_remesh_model_only_with_restore_mesh_on_retry(
) {
    for restore_mesh in [false, true] {
        let mut model = load_retrying_model(restore_mesh, 0.25);
        let dt = model.dt;
        // Remesh until a remesh runs without a split or merge (`do_mesh`
        // runs `remesh` on every call, `evolve.f90:1961-1989`).
        let mut found = None;
        for _ in 0..40 {
            let nz = model.nz;
            let dq_before = bits(&model.dq[..nz]);
            let (ns, nm, snap) =
                remesh_star_before_step(&mut model, dt).expect("remesh");
            set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
            if ns + nm == 0 {
                found = Some((dq_before, snap));
                break;
            }
        }
        let (dq_before, snap) =
            found.expect("fixture: a remesh without a split or merge");
        match snap {
            Some(buf) => {
                assert!(restore_mesh, "snapshot kept without the control");
                let mut restored = model.clone();
                buf.restore_into(&mut restored).expect("restore");
                assert_eq!(bits(&restored.dq[..restored.nz]), dq_before);
            }
            None => assert!(!restore_mesh, "restore_mesh_on_retry drops it"),
        }
    }
}

/// Asks for `retries` retries from `extras_check_model` and records `dq_old`
/// (`len = nz`) at every call.
struct RetryAndRecordDqOld {
    retries: usize,
    dq_old: Vec<Vec<f64>>,
}

impl StarExtras for RetryAndRecordDqOld {
    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.dq_old.push(m.dq_old.clone());
        if self.dq_old.len() <= self.retries {
            ExtrasDirective::Retry
        } else {
            ExtrasDirective::KeepGoing
        }
    }
}

#[test]
fn test_every_retry_without_remesh_normalizes_a_fresh_copy_of_prev_mesh_dq() {
    // `prepare_to_retry` copies the stored `prev_mesh_dq` into `dq_old` and
    // normalizes that copy on every retry (`evolve.f90:2194-2202`), so every
    // retry sees the same `dq_old`, not a second normalization of the last.
    let mut model = load_retrying_model(true, 1.0);
    model.override_controls_with("test:retry_mesh_restore", "test setup", |__cfg| {
        __cfg.max_tries1 = 250;
        __cfg.solver_max_tries_before_reject = 25;
        __cfg.max_tries_for_retry = 25;
    }).unwrap();
    let nz = model.nz;
    let raw = model.dq[..nz].to_vec();
    let once = upstream_normalize_dqs(&raw);
    assert_ne!(
        bits(&upstream_normalize_dqs(&once)),
        bits(&once),
        "fixture: normalize_dqs must not be idempotent on this dq"
    );
    let mut extras = RetryAndRecordDqOld {
        retries: 3,
        dq_old: Vec::new(),
    };
    let rep = star_evolve_step_with_extras(
        &mut model,
        false,
        false,
        true,
        &mut extras,
    )
    .expect("the step converges after three retries");
    assert_eq!(rep.retries, 3);
    assert_eq!(extras.dq_old.len(), 4);
    assert_eq!(
        bits(&extras.dq_old[0]),
        bits(&raw),
        "first try: dq_old = dq"
    );
    for (i, dq_old) in extras.dq_old.iter().enumerate().skip(1) {
        assert_eq!(bits(dq_old), bits(&once), "retry {i}");
    }
}

/// Records `have_mlt_vc` and `nz` at `extras_check_model` and after each
/// retry's `set_current_to_old`; asks for one retry.
#[derive(Default)]
struct RetryAndRecordHaveMltVc {
    checks: usize,
    at_check: Vec<(bool, usize)>,
    at_retry: Vec<(bool, usize)>,
}

impl StarExtras for RetryAndRecordHaveMltVc {
    fn other_set_current_to_old(&mut self, m: &mut StarModel) {
        self.at_retry.push((m.aux.have_mlt_vc, m.nz));
    }

    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.checks += 1;
        self.at_check.push((m.aux.have_mlt_vc, m.nz));
        if self.checks == 1 {
            ExtrasDirective::Retry
        } else {
            ExtrasDirective::KeepGoing
        }
    }
}

#[test]
fn test_342_retry_restoring_the_pre_remesh_model_keeps_have_mlt_vc() {
    // `#342`: the converged first try sets `have_mlt_vc`
    // (`star/private/evolve.f90:697-698`); the `restore_mesh_on_retry`
    // branch of `prepare_to_retry` replaces only the `*_old` arrays and
    // `nz_old` (`evolve.f90:2192-2209`) and `set_current_to_old` does not
    // touch the flag (`evolve_support.f90:147-240`), so the retry starts with
    // it set even though it restores the pre-remesh model.
    let mut model = load_retrying_model(true, 0.25);
    model.override_controls_with("test:retry_mesh_restore", "test setup", |__cfg| {
        __cfg.max_tries1 = 250;
        __cfg.solver_max_tries_before_reject = 25;
        __cfg.max_tries_for_retry = 25;
    }).unwrap();
    model.aux.have_mlt_vc = false;
    let nz_start = model.nz;
    let mut extras = RetryAndRecordHaveMltVc::default();
    let rep = star_evolve_step_with_extras(
        &mut model,
        true,
        false,
        true,
        &mut extras,
    )
    .expect("the step converges after one retry");
    assert_eq!(rep.retries, 1);
    assert_ne!(
        extras.at_check[0].1, nz_start,
        "fixture: the first try must remesh"
    );
    assert!(extras.at_check[0].0, "the converged first try sets it");
    assert_eq!(
        extras.at_retry,
        vec![(true, nz_start)],
        "the retry restores the pre-remesh model and keeps have_mlt_vc"
    );
}
