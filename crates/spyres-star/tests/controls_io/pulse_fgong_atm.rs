// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for [`spyres_star::pulse::fgong`] atmospheric attachment
//! (`add_atmosphere = true` via `build_atm` and `store_point_data_atm`), loud
//! unsupported/invalid error checks, `#746` `eos_proc` `log10(pgas) * LN10`
//! consistency, and `astero_adipls` FGONG comparison evolving 50 steps from
//! `mesa_test_inputs` via `run_do_one_stage` and checking exact `to_bits()`
//! equality on all `69,535` FGONG words against `a0tap/store_000001.fgong.bin`
//! in `mesa_adipls_captures` (`SPYRES_ADIPLS_CAPTURES` or the fetched data
//! directory).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use spyres_atm::radiation_pressure;
use spyres_const::{LN10, RSUN, STANDARD_CGRAV};
use spyres_eos::{eos_dt_get, HelmTable, I_LN_PGAS};
use spyres_math::log10;
use spyres_star::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use spyres_star::inlist::runner::{
    run_do_one_stage, ExtrasDirective, StarExtras, StarLogsOptions,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHandle, OtherKapGetHook, OtherKapGetResult,
};
use spyres_star::pulse::fgong::{get_fgong_data, PulseDataInput};
use spyres_star::pulse::gyre_data::GyreDataError;
use spyres_star::pulse::write::{FGONG_ICONST, FGONG_IVAR};
use spyres_star::{
    eval_photosphere_info, load_zams_model, set_hydro_vars, InlistLoadOptions,
    StarControls, StarJobControls, StarModel,
};

fn build_hydrated_solar_zams() -> StarModel {
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

#[test]
fn test_fgong_atm_t_tau_modes_monotonicity_interior_identity_and_eos_consistency(
) {
    let base_model = build_hydrated_solar_zams();
    let base_input = PulseDataInput::from_model(&base_model).expect("input");
    assert_eq!(
        base_input
            .atm
            .expect("atm input")
            .atm_build_dlogtau
            .to_bits(),
        0x3F84_7AE1_4000_0000,
        "atm_build_dlogtau must match MESA controls.defaults real literal"
    );
    let (base_g, base_pd) =
        get_fgong_data(&base_input, true, false, false).expect("no-atm fgong");
    assert_eq!(base_g.len(), FGONG_ICONST);
    assert_eq!(base_pd.len(), base_model.nz);
    assert_eq!(base_g[14], STANDARD_CGRAV);
    let phot = eval_photosphere_info(&base_model);
    let r_outer = RSUN * phot.r_rsun;
    assert!((base_g[1] - r_outer).abs() <= 1.0e-12 * r_outer);

    let ht = HelmTable::builtin().expect("helm table");
    let xa_surf = &base_model.xa[0..base_model.species];

    for opacity_mode in [
        AtmTTauOpacity::Fixed,
        AtmTTauOpacity::Iterated,
        AtmTTauOpacity::Varying,
    ] {
        let mut model = base_model.clone();
        model.override_controls_with("test:pulse_fgong_atm", "test setup", |__cfg| {
            __cfg.atm_option = AtmOption::TTau;
            __cfg.atm_t_tau_relation = AtmTTauRelation::Eddington;
            __cfg.atm_t_tau_opacity = opacity_mode;
        }).unwrap();

        let input = PulseDataInput::from_model(&model).expect("atm input");
        let (g, pd) = get_fgong_data(&input, true, false, true)
            .expect("T_tau atmosphere fgong");
        assert_eq!(g, base_g, "global_data changed with add_atmosphere=true");
        assert!(
            pd.len() > base_pd.len(),
            "add_atmosphere=true ({opacity_mode:?}) must prepend atm points"
        );
        let n_atm_added = pd.len() - base_pd.len();

        // Outermost atmospheric point sits above r[0] with q=1 (lnq=0).
        assert!(pd[0][0] > model.r[0]);
        assert_eq!(pd[0][1], 0.0);
        assert_eq!(pd[0][6], model.lum[0]);
        assert_eq!(pd[0][8], 0.0);
        assert_eq!(pd[0][15], 0.0);
        assert_eq!(pd[0][18], 0.0);

        // Radius must stay strictly decreasing across atm and atm->env boundary.
        for j in 1..pd.len() {
            assert!(
                pd[j][0] < pd[j - 1][0],
                "non-monotonic r at j={j} ({opacity_mode:?}): prev={} cur={}",
                pd[j - 1][0],
                pd[j][0]
            );
        }
        assert_eq!(pd.last().expect("center")[0], 0.0);

        // Interior envelope and center rows stay bit-identical to add_atmosphere=false.
        assert_eq!(&pd[n_atm_added..], base_pd.as_slice());

        // Guard #746: atmosphere EOS pressure uses log10(pgas) * LN10.
        for (j, row) in pd[..n_atm_added].iter().enumerate() {
            let t = row[2];
            let p_tot = row[3];
            let rho = row[4];
            let p_gas = p_tot - radiation_pressure(t);
            assert!(
                p_gas > 0.0 && t > 0.0 && rho > 0.0,
                "invalid atm thermodynamics at j={j} ({opacity_mode:?})"
            );
            let eos = eos_dt_get(
                ht,
                rho,
                t,
                &model.chem_id,
                xa_surf,
                &model.eos_config,
            )
            .expect("eos_dt_get");
            let expected_ln_pgas = log10(p_gas) * LN10;
            assert!(
                (eos.res[I_LN_PGAS] - expected_ln_pgas).abs() <= 1.0e-8,
                "EOS lnPgas mismatch at j={j} ({opacity_mode:?}): eos={} expected={}",
                eos.res[I_LN_PGAS],
                expected_ln_pgas
            );
        }
    }
}

#[test]
fn test_fgong_atm_unsupported_options_and_missing_inputs_fail_loudly() {
    let base_model = build_hydrated_solar_zams();

    // Non-T_tau atmosphere options end in upstream's `mesa_error`
    // (`star/private/atm_support.f90:1021-1023`).
    for bad_opt in [AtmOption::Table, AtmOption::IrradiatedGrey] {
        let mut model = base_model.clone();
        model.override_controls_with("test:pulse_fgong_atm", "test setup", |__cfg| {
            __cfg.atm_option = bad_opt;
        }).unwrap();
        let input = PulseDataInput::from_model(&model).expect("input");
        let err = get_fgong_data(&input, true, false, true)
            .expect_err("non-T_tau build_atm is a mesa_error");
        assert!(
            matches!(err, GyreDataError::Upstream(m) if m.contains("mesa_error")),
            "unexpected error for {bad_opt:?}: {err}"
        );
    }

    // `use_other_kap` with no hook: upstream's `null_other_kap_get` fails
    // (`star/other/other_kap.f90:70-71`).
    let mut other_kap = base_model.clone();
    other_kap.override_controls_with("test:pulse_fgong_atm", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    other_kap.aux.other_kap_get = None;
    let input_other_kap =
        PulseDataInput::from_model(&other_kap).expect("input");
    assert!(matches!(
        get_fgong_data(&input_other_kap, true, false, true),
        Err(GyreDataError::Upstream(m)) if m.contains("other_kap.f90:70-71")
    ));

    // atm = None must fail loudly with Upstream when add_atmosphere = true.
    let mut no_atm_input = PulseDataInput::from_model(&base_model).expect("in");
    no_atm_input.atm = None;
    assert!(matches!(
        get_fgong_data(&no_atm_input, true, false, true),
        Err(GyreDataError::Upstream(_))
    ));

    // Missing h1 or he4 must fail loudly even when add_atmosphere = true.
    let mut no_h1 = PulseDataInput::from_model(&base_model).expect("in");
    no_h1.iso.h1 = None;
    no_h1.dxdt_nuc_h1 = None;
    assert!(matches!(
        get_fgong_data(&no_h1, true, false, true),
        Err(GyreDataError::Upstream(_))
    ));

    let mut no_he4 = PulseDataInput::from_model(&base_model).expect("in");
    no_he4.iso.he4 = None;
    assert!(matches!(
        get_fgong_data(&no_he4, true, false, true),
        Err(GyreDataError::Upstream(_))
    ));
}

#[derive(Debug)]
struct CapturedFgongBin {
    iconst: usize,
    ivar: usize,
    nn: usize,
    global_data: Vec<f64>,
    point_data: Vec<f64>,
}

fn read_captured_fgong_bin(path: &Path) -> CapturedFgongBin {
    let file = File::open(path).unwrap_or_else(|e| {
        panic!("failed to open {}: {e}", path.display());
    });
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .unwrap_or_else(|e| panic!("read failed {}: {e}", path.display()));
    assert!(raw.len() >= 12, "truncated header in {}", path.display());
    let iconst =
        usize::try_from(i32::from_le_bytes(raw[0..4].try_into().unwrap()))
            .expect("non-negative iconst");
    let ivar =
        usize::try_from(i32::from_le_bytes(raw[4..8].try_into().unwrap()))
            .expect("non-negative ivar");
    let nn =
        usize::try_from(i32::from_le_bytes(raw[8..12].try_into().unwrap()))
            .expect("non-negative nn");
    let expected_bytes = 12 + 8 * iconst + 8 * ivar * nn;
    assert_eq!(
        raw.len(),
        expected_bytes,
        "byte size mismatch in {}",
        path.display()
    );
    let mut global_data = Vec::with_capacity(iconst);
    for i in 0..iconst {
        let off = 12 + 8 * i;
        global_data
            .push(f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
    }
    let mut point_data = Vec::with_capacity(ivar * nn);
    let base = 12 + 8 * iconst;
    for i in 0..(ivar * nn) {
        let off = base + 8 * i;
        point_data
            .push(f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
    }
    CapturedFgongBin {
        iconst,
        ivar,
        nn,
        global_data,
        point_data,
    }
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir(&path).unwrap_or_else(|e| {
            panic!("failed to create scratch dir {}: {e}", path.display());
        });
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn copy_astero_adipls_inputs(src_dir: &Path, dst_dir: &Path) {
    let entries = std::fs::read_dir(src_dir).unwrap_or_else(|e| {
        panic!("failed to list {}: {e}", src_dir.display());
    });
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| {
            panic!("failed to read entry in {}: {e}", src_dir.display());
        });
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let needed = name.starts_with("inlist")
            || Path::new(name).extension().is_some_and(|ext| ext == "list")
            || name == "standard_zams.mod";
        if !needed {
            continue;
        }
        let dst = dst_dir.join(name);
        std::fs::copy(&path, &dst).unwrap_or_else(|e| {
            panic!(
                "failed to copy {} -> {}: {e}",
                path.display(),
                dst.display()
            );
        });
    }
}

struct CaptureFgongAtStep50 {
    captured: Option<(usize, Vec<f64>, Vec<Vec<f64>>)>,
}

impl StarExtras for CaptureFgongAtStep50 {
    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        if m.model_number == 50 && self.captured.is_none() {
            assert!(
                spyres_star::io::report::cached_photosphere_info(m).is_ok(),
                "photosphere cache must be populated before model 50 check"
            );
            let input =
                PulseDataInput::from_model(m).expect("evolved pulse input");
            let (g, pd) = get_fgong_data(&input, true, false, true)
                .expect("evolved astero_adipls fgong");
            self.captured = Some((m.model_number, g, pd));
            return ExtrasDirective::Terminate(String::from("captured_50"));
        }
        ExtrasDirective::KeepGoing
    }
}

fn evolve_astero_adipls_to_step_50(
    case_dir: &Path,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let scratch = ScratchDir::create("spyres_fgong_capture");
    copy_astero_adipls_inputs(case_dir, scratch.path());
    let mut extras = CaptureFgongAtStep50 { captured: None };
    let outcome = run_do_one_stage(
        scratch.path(),
        "inlist_astero_adipls_header",
        None,
        None,
        Some(52),
        StarLogsOptions::default(),
        InlistLoadOptions {
            allow_unsupported_controls: true,
            resolution_factor: None,
        },
        &mut extras,
        Instant::now(),
    )
    .unwrap_or_else(|e| {
        panic!("run_do_one_stage failed for {}: {e}", case_dir.display());
    });
    assert!(
        outcome.terminated_by_extras,
        "expected extras stop at model 50, got steps={} term={:?}",
        outcome.report.steps_taken, outcome.report.termination_code
    );
    let (model_number, g, pd) = extras
        .captured
        .expect("model 50 FGONG capture was not produced");
    assert_eq!(model_number, 50);
    (g, pd)
}

fn resolve_astero_adipls_fgong_path() -> Option<PathBuf> {
    let rel = "astero_adipls/a0tap/store_000001.fgong.bin";
    if let Some(v) =
        std::env::var_os("SPYRES_ADIPLS_CAPTURES").filter(|v| !v.is_empty())
    {
        let root = PathBuf::from(v);
        assert!(
            root.is_dir(),
            "SPYRES_ADIPLS_CAPTURES path `{}` is not a directory",
            root.display()
        );
        let fgong_path = root.join(rel);
        assert!(
            fgong_path.is_file(),
            "missing `{}` under SPYRES_ADIPLS_CAPTURES",
            fgong_path.display()
        );
        return Some(fgong_path);
    }
    let root =
        spyres_utils::resolve_spyres_data_dir().join("mesa_adipls_captures");
    let fgong_path = root.join(rel);
    if fgong_path.is_file() {
        return Some(fgong_path);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "the mesa_adipls_captures FGONG store is missing (`{}`; set \
         SPYRES_ADIPLS_CAPTURES, run `spyres data fetch \
         --include-test-inputs`, or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally); \
         #2190",
        fgong_path.display()
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): missing {}",
        fgong_path.display()
    );
    None
}

#[test]
fn test_fgong_atm_parity_against_astero_adipls_capture() {
    let Some(case_dir) = spyres_utils::require_mesa_test_input_path(
        "astero/test_suite/astero_adipls",
    ) else {
        return;
    };
    let Some(fgong_path) = resolve_astero_adipls_fgong_path() else {
        return;
    };

    let (g, pd) = evolve_astero_adipls_to_step_50(&case_dir);
    let cap = read_captured_fgong_bin(&fgong_path);

    assert_eq!(cap.iconst, FGONG_ICONST);
    assert_eq!(cap.ivar, FGONG_IVAR);
    assert_eq!(g.len(), cap.global_data.len());
    assert_eq!(pd.len(), cap.nn);
    for idx in 0..FGONG_ICONST {
        let got_v = g[idx];
        let cap_v = cap.global_data[idx];
        assert_eq!(
            got_v.to_bits(),
            cap_v.to_bits(),
            "astero_adipls global[{idx}] got={got_v:.17e} ({:#018x}) \
             cap={cap_v:.17e} ({:#018x})",
            got_v.to_bits(),
            cap_v.to_bits()
        );
    }

    for (j, pd_row) in pd.iter().enumerate() {
        let base = j * FGONG_IVAR;
        assert_eq!(pd_row.len(), FGONG_IVAR);
        for (row, &got_v) in pd_row.iter().enumerate() {
            let cap_v = cap.point_data[base + row];
            assert_eq!(
                got_v.to_bits(),
                cap_v.to_bits(),
                "astero_adipls point[j={j}, row={row}] got={got_v:.17e} \
                 ({:#018x}) cap={cap_v:.17e} ({:#018x})",
                got_v.to_bits(),
                cap_v.to_bits()
            );
        }
    }
}

/// An `other_kap_get` hook returning `kap_get` scaled by `factor`, recording
/// the zone index `k` of each call.
struct ScaledKap {
    factor: f64,
    ks: std::sync::Mutex<Vec<usize>>,
}

impl OtherKapGetHook for ScaledKap {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, spyres_star::StarError> {
        self.ks.lock().expect("ks").push(args.k);
        let mut out = args.kap_get()?;
        out.kap *= self.factor;
        Ok(out)
    }
}

/// With `use_other_kap`, the atmosphere `kap_proc` of `build_atm` calls the
/// hook with `k = 0` (`star/private/atm_support.f90:1262-1266`,
/// `star/private/kap_support.f90:481-487`): scaling the opacity moves the
/// atmosphere rows and leaves the interior rows unchanged.
#[test]
fn test_fgong_build_atm_calls_other_kap_hook_with_k_zero() {
    let mut model = build_hydrated_solar_zams();
    model.override_controls_with("test:pulse_fgong_atm", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::TTau;
        __cfg.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
    }).unwrap();
    let input = PulseDataInput::from_model(&model).expect("input");
    let (_, plain) =
        get_fgong_data(&input, true, false, true).expect("kap_get atm");

    let hook = std::sync::Arc::new(ScaledKap {
        factor: 3.0,
        ks: std::sync::Mutex::new(Vec::new()),
    });
    model.override_controls_with("test:pulse_fgong_atm", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    model.aux.other_kap_get = Some(OtherKapGetHandle(hook.clone()));
    let input = PulseDataInput::from_model(&model).expect("input");
    let (_, scaled) =
        get_fgong_data(&input, true, false, true).expect("hook atm");
    let ks = hook.ks.lock().expect("ks").clone();
    assert!(!ks.is_empty(), "other_kap_get not called");
    assert!(ks.iter().all(|&k| k == 0), "{ks:?}");
    assert_ne!(scaled[0], plain[0], "atmosphere ignores the hook opacity");
    let n_int = model.nz;
    assert_eq!(
        scaled[scaled.len() - n_int..],
        plain[plain.len() - n_int..],
        "interior rows depend only on the star"
    );
}
