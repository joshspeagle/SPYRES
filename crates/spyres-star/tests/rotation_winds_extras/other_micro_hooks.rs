// SPDX-License-Identifier: GPL-3.0-or-later
//! Call points of the `other_kap_get` (`star/private/kap_support.f90:481-487`)
//! and `other_screening` (`star/private/net.f90:79-82`,
//! `rates/public/rates_lib.f90:632-633, 837-838`) hooks inside
//! `set_hydro_vars`.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_rates::{
    OtherScreening, RatesError, ScreenEval, ScreenInfo, ScreeningMode,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
    OtherScreeningHandle,
};
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarError, StarJobControls,
    StarModel,
};

fn zams_1msun() -> StarModel {
    let ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    load_zams_model(ctrl, StarJobControls::default()).expect("1 Msun ZAMS")
}

/// `my_kap_get` of `star/test_suite/other_physics_hooks`
/// (`star/test_suite/other_physics_hooks/src/run_star_extras.f90:308-352`):
/// calls `kap_get` with its own arguments. Counts calls and records the
/// cell numbers.
#[derive(Default)]
struct ForwardKap {
    calls: AtomicUsize,
    max_k: AtomicUsize,
}

impl OtherKapGetHook for ForwardKap {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.max_k.fetch_max(args.k, Ordering::Relaxed);
        assert!(args.k >= 1, "cell numbers are 1-based");
        args.kap_get()
    }
}

struct ConstKap;

impl OtherKapGetHook for ConstKap {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        Ok(OtherKapGetResult {
            kap_fracs: [0.0, 1.0, 0.0, 0.0],
            kap: 0.5,
            dlnkap_dlnrho: 0.25,
            dlnkap_dlnt: -0.75,
            dlnkap_dxa: vec![0.0; args.xa.len()],
        })
    }
}

#[test]
fn test_other_kap_get_forwarding_to_kap_get_reproduces_default_opacity() {
    let mut m_default = zams_1msun();
    let mut m_hook = m_default.clone();
    set_hydro_vars(&mut m_default, false, false).expect("default");

    let hook = Arc::new(ForwardKap::default());
    m_hook.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    m_hook.aux.other_kap_get = Some(OtherKapGetHandle(hook.clone()));
    set_hydro_vars(&mut m_hook, false, false).expect("hooked");

    let nz = m_hook.nz;
    assert!(hook.calls.load(Ordering::Relaxed) >= nz);
    assert_eq!(hook.max_k.load(Ordering::Relaxed), nz);
    for k in 0..nz {
        assert_eq!(
            m_hook.opacity[k].to_bits(),
            m_default.opacity[k].to_bits(),
            "opacity at k={k}"
        );
        assert_eq!(
            m_hook.d_opacity_dlnd[k].to_bits(),
            m_default.d_opacity_dlnd[k].to_bits(),
            "d_opacity_dlnd at k={k}"
        );
    }

    // The hook runs on every evaluation: no cached result is restored.
    let before = hook.calls.load(Ordering::Relaxed);
    set_hydro_vars(&mut m_hook, false, false).expect("hooked again");
    assert!(hook.calls.load(Ordering::Relaxed) >= before + nz);
}

#[test]
#[allow(clippy::float_cmp)]
fn test_other_kap_get_result_replaces_kap_get_in_every_cell() {
    let mut m = zams_1msun();
    m.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    m.aux.other_kap_get = Some(OtherKapGetHandle::new(ConstKap));
    set_hydro_vars(&mut m, false, false).expect("hooked");
    // `micro.f90:622-652` with `opacity_factor = 1`: `opacity = kap`,
    // `d_opacity_dlnd = kap * dlnkap_dlnd`.
    for k in 0..m.nz {
        assert_eq!(m.opacity[k], 0.5, "k={k}");
        assert_eq!(m.d_opacity_dlnd[k], 0.5 * 0.25, "k={k}");
        assert_eq!(m.d_opacity_dlnt[k], 0.5 * -0.75, "k={k}");
    }
}

#[test]
fn test_use_other_kap_without_hook_is_an_explicit_error() {
    let mut m = zams_1msun();
    m.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    let err = set_hydro_vars(&mut m, false, false)
        .expect_err("use_other_kap without a hook must fail");
    assert!(err.to_string().contains("use_other_kap"), "{err}");
}

/// `my_screening` of `star/test_suite/other_physics_hooks`
/// (`star/test_suite/other_physics_hooks/src/run_star_extras.f90:356-373`):
/// `screen = 1`. Counts calls.
#[derive(Default)]
struct UnitScreening {
    calls: AtomicUsize,
}

impl OtherScreening for UnitScreening {
    fn other_screening(
        &self,
        _sc: &ScreenInfo,
        _z1: f64,
        _z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(ScreenEval {
            scor: 1.0,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        })
    }
}

#[test]
fn test_unit_other_screening_replaces_chugunov_in_do_net() {
    let mut m_chugunov = zams_1msun();
    assert_eq!(m_chugunov.controls.screening_mode, ScreeningMode::Chugunov);
    let mut m_none = m_chugunov.clone();
    let mut m_hook = m_chugunov.clone();
    set_hydro_vars(&mut m_chugunov, false, false).expect("chugunov");
    m_none.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.screening_mode = ScreeningMode::NoScreening;
    }).unwrap();
    set_hydro_vars(&mut m_none, false, false).expect("no screening");

    let hook = Arc::new(UnitScreening::default());
    m_hook.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_screening = true;
    }).unwrap();
    m_hook.aux.other_screening = Some(OtherScreeningHandle(hook.clone()));
    set_hydro_vars(&mut m_hook, false, false).expect("hooked");

    let calls = hook.calls.load(Ordering::Relaxed);
    assert!(calls > 0, "other_screening never called");
    let nz = m_hook.nz;
    for k in 0..nz {
        assert_eq!(
            m_hook.eps_nuc[k].to_bits(),
            m_none.eps_nuc[k].to_bits(),
            "eps_nuc at k={k}"
        );
    }
    assert!(
        (0..nz)
            .any(|k| m_hook.eps_nuc[k].to_bits()
                != m_chugunov.eps_nuc[k].to_bits()),
        "the hook must replace chugunov screening"
    );

    set_hydro_vars(&mut m_hook, false, false).expect("hooked again");
    assert!(
        hook.calls.load(Ordering::Relaxed) > calls,
        "a cached net result must not skip the hook"
    );
}

/// With no hook upstream's `other_screening` stays `null()`
/// (`star_data/public/star_data_procedures.inc:121-122`), so the pointer
/// `net.f90:79-82` passes on is not associated (`rates_lib.f90:632`) and the
/// configured `screening_mode` runs: bit-identical to the flag off.
#[test]
fn test_use_other_screening_without_hook_is_bit_identical_to_flag_off() {
    let mut m_off = zams_1msun();
    let mut m_on = m_off.clone();
    set_hydro_vars(&mut m_off, false, false).expect("flag off");
    assert!(m_off.eps_nuc.iter().any(|&e| e != 0.0), "burning model");
    m_on.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_screening = true;
    }).unwrap();
    assert!(m_on.aux.other_screening.is_none());
    set_hydro_vars(&mut m_on, false, false).expect("flag on, no hook");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&m_on.eps_nuc), bits(&m_off.eps_nuc), "eps_nuc");
    assert_eq!(
        bits(&m_on.d_epsnuc_dlnd),
        bits(&m_off.d_epsnuc_dlnd),
        "d_epsnuc_dlnd"
    );
    assert_eq!(
        bits(&m_on.d_epsnuc_dlnt),
        bits(&m_off.d_epsnuc_dlnt),
        "d_epsnuc_dlnt"
    );
    assert_eq!(bits(&m_on.dxdt_nuc), bits(&m_off.dxdt_nuc), "dxdt_nuc");
}

/// Screening factor depending on the pair and the context, with a
/// configurable `parallel_safe`.
struct PairScreening {
    parallel_safe: bool,
}

impl OtherScreening for PairScreening {
    fn other_screening(
        &self,
        sc: &ScreenInfo,
        z1: f64,
        z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Ok(ScreenEval {
            scor: 1.0 + 1.0e-3 * z1 * z2 * sc.zbar,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        })
    }

    fn parallel_safe(&self) -> bool {
        self.parallel_safe
    }
}

/// Forwards to `kap_get`, with a configurable `parallel_safe`.
struct ForwardKapSafety {
    parallel_safe: bool,
}

impl OtherKapGetHook for ForwardKapSafety {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        args.kap_get()
    }

    fn parallel_safe(&self) -> bool {
        self.parallel_safe
    }
}

fn run_hooked(threads: usize, parallel_safe: bool) -> (Vec<u64>, Vec<u64>) {
    let mut m = zams_1msun();
    m.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    m.aux.other_kap_get =
        Some(OtherKapGetHandle::new(ForwardKapSafety { parallel_safe }));
    m.override_controls_with("test:other_micro_hooks", "test setup", |__cfg| {
        __cfg.use_other_screening = true;
    }).unwrap();
    m.aux.other_screening =
        Some(OtherScreeningHandle::new(PairScreening { parallel_safe }));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");
    pool.install(|| set_hydro_vars(&mut m, false, false))
        .expect("hooked set_hydro_vars");
    (
        m.eps_nuc.iter().map(|v| v.to_bits()).collect(),
        m.opacity.iter().map(|v| v.to_bits()).collect(),
    )
}

/// `parallel_safe = false` (cell by cell on the calling thread) and `true`
/// (the parallel cell loop), each in a 1-thread and a 4-thread rayon pool:
/// cells are independent, so all four runs agree bit for bit in `eps_nuc`
/// and `opacity`.
#[test]
fn test_hook_parallel_safe_false_and_true_agree_bitwise_in_1_and_4_threads() {
    let reference = run_hooked(1, false);
    assert_ne!(reference.0.len(), 0);
    for (threads, parallel_safe) in [(4, false), (1, true), (4, true)] {
        let out = run_hooked(threads, parallel_safe);
        assert_eq!(
            out.0, reference.0,
            "eps_nuc: {threads} threads, parallel_safe = {parallel_safe}"
        );
        assert_eq!(
            out.1, reference.1,
            "opacity: {threads} threads, parallel_safe = {parallel_safe}"
        );
    }
}
