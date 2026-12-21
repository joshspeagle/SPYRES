// SPDX-License-Identifier: GPL-3.0-or-later
//! Real `binary/double_bh` `x700` photo-restart fill-invariance and
//! end-to-end MESA `26.4.1` comparison tests (`#796`).

#![forbid(unsafe_code)]

use spyres_runner::{run_binary_test_suite_photo_restart_with_extras};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_binary::{BinaryCompanion, BinaryExtras, BinaryExtrasAction, BinaryLogsOptions, BinaryPhotoRestartReport, BinarySystem};
use spyres_const::{LSUN, MSUN, RSUN, SECDAY};
use spyres_math::{exp10, log10, pow};
use spyres_star::state::star_lib::star_write_model;
use spyres_star::{center_avg_x_by_name, compute_power_categories, InlistLoadOptions, StarError, StarModel};
use spyres_utils::sha256::compute_sha256_file;
use spyres_utils::{require_zero_skips_enabled, resolve_spyres_data_dir};

const EXPECTED_MESA_FINAL_MOD_SHA256: &str =
    "63058a13b65d8f66b622a0b8454225e6b2b183007ce4cd5f113523ff88dfbd1a";

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_bin_796_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp root");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn resolve_mesa_histories_dir() -> PathBuf {
    if let Some(val) = std::env::var_os("SPYRES_HISTORIES_DIR") {
        if !val.is_empty() {
            return PathBuf::from(val);
        }
    }
    let data_dir = resolve_spyres_data_dir();
    if let Some(parent) = data_dir.parent() {
        let cand = parent.join("mesa_histories");
        if cand.is_dir() {
            return cand;
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("spyres").join("mesa_histories");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("spyres")
                .join("mesa_histories");
        }
    }
    PathBuf::from(".spyres_histories")
}

fn require_mesa_history_path(rel_path: &str) -> Option<PathBuf> {
    let path = resolve_mesa_histories_dir().join(rel_path);
    if path.exists() {
        return Some(path);
    }
    assert!(
        !require_zero_skips_enabled(),
        "missing required MESA 26.4.1 reference history `{}` (run \
         `spyres data fetch --include-test-inputs` or set \
         SPYRES_REQUIRE_ZERO_SKIPS=0)",
        path.display()
    );
    None
}

fn species_frac(
    star: &StarModel,
    zone: usize,
    iso: &str,
    fallback: f64,
) -> f64 {
    if star.nz == 0 || star.species == 0 {
        return fallback;
    }
    let k = zone.min(star.nz - 1);
    star.iso_names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(iso))
        .map_or(fallback, |j| star.cell_xa(k)[j])
}

/// Faithful port of `binary/test_suite/double_bh/src/run_star_extras.f90:55-206`.
fn eval_brott_wind_msun_yr(
    l1: f64,
    m1: f64,
    r1: f64,
    t1: f64,
    xs: f64,
    z_div_z_solar: f64,
) -> f64 {
    let log_z = log10(z_div_z_solar);
    let teff_jump = 1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log_z));
    let alfa_vink = if t1 > 27_500.0 {
        1.0
    } else if t1 < 22_500.0 {
        0.0
    } else {
        let dt = 100.0;
        if t1 > teff_jump + dt {
            1.0
        } else if t1 < teff_jump - dt {
            0.0
        } else {
            (t1 - (teff_jump - dt)) / (2.0 * dt)
        }
    };
    let w1 = if alfa_vink > 0.0 {
        let vinf_div_vesc = 2.6 * pow(z_div_z_solar, 0.13);
        let log_t = log10(t1 / 4.0e4);
        let log_mdot = -6.697 + 2.194 * log10(l1 / LSUN / 1.0e5)
            - 1.313 * log10(m1 / MSUN / 30.0)
            - 1.226 * log10(vinf_div_vesc / 2.0)
            + 0.933 * log_t
            - 10.92 * (log_t * log_t)
            + 0.85 * log_z;
        exp10(log_mdot)
    } else {
        0.0
    };
    let w2 = if alfa_vink < 1.0 {
        let vinf_div_vesc = 1.3 * pow(z_div_z_solar, 0.13);
        let log_mdot = -6.688 + 2.210 * log10(l1 / LSUN / 1.0e5)
            - 1.339 * log10(m1 / MSUN / 30.0)
            - 1.601 * log10(vinf_div_vesc / 2.0)
            + 1.07 * log10(t1 / 2.0e4)
            + 0.85 * log_z;
        exp10(log_mdot)
    } else {
        0.0
    };
    let vink_wind = alfa_vink * w1 + (1.0 - alfa_vink) * w2;
    let nieu_wind = exp10(
        -14.02
            + 1.24 * log10(l1 / LSUN)
            + 0.16 * log10(m1 / MSUN)
            + 0.81 * log10(r1 / RSUN)
            + 0.85 * log_z,
    );
    let hamann_wind =
        exp10(-11.95 + 1.5 * log10(l1 / LSUN) - 2.85 * xs + 0.85 * log_z)
            / 10.0;
    if t1 < teff_jump {
        vink_wind.max(nieu_wind)
    } else {
        let alfa = if xs > 0.7 {
            1.0
        } else if xs > 0.4 && xs < 0.7 {
            (xs - 0.4) / 0.3
        } else {
            0.0
        };
        alfa * vink_wind + (1.0 - alfa) * hamann_wind
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StepRotSnapshot {
    star1_model: usize,
    star1_omega_bits: Vec<u64>,
    star1_irot_bits: Vec<u64>,
    star2_model: usize,
    star2_omega_bits: Vec<u64>,
    star2_irot_bits: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StepFillAudit {
    model_number: usize,
    star1_hits: (usize, usize),
    star1_last_fill_bits: Option<u64>,
    star2_hits: (usize, usize),
    star2_last_fill_bits: Option<u64>,
}

/// Faithful port of `binary/test_suite/double_bh/src/run_binary_extras.f90`
/// and `run_star_extras.f90` with an optional test override for
/// `remesh_omega_storage.uninitialized_fill` and per-step checks (`#796`).
struct DoubleBhRestartExtras {
    uninitialized_fill_override: Option<f64>,
    record_rot_snapshots: bool,
    save_star_models_dir: Option<PathBuf>,
    step_rot_snapshots: Vec<StepRotSnapshot>,
    step_fill_audits: Vec<StepFillAudit>,
}

impl DoubleBhRestartExtras {
    fn new(
        uninitialized_fill_override: Option<f64>,
        record_rot_snapshots: bool,
        save_star_models_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            uninitialized_fill_override,
            record_rot_snapshots,
            save_star_models_dir,
            step_rot_snapshots: Vec::new(),
            step_fill_audits: Vec::new(),
        }
    }

    fn record_snapshot_and_save(&mut self, bin: &BinarySystem) {
        if !self.record_rot_snapshots {
            return;
        }
        let s1 = bin.star_ref(1).expect("star 1 snapshot");
        let s2 = bin.star_ref(2).expect("star 2 snapshot");
        let bits = |vals: &[f64], nz: usize| -> Vec<u64> {
            vals.iter().take(nz).map(|v| v.to_bits()).collect()
        };
        self.step_rot_snapshots.push(StepRotSnapshot {
            star1_model: s1.model_number,
            star1_omega_bits: bits(&s1.omega, s1.nz),
            star1_irot_bits: bits(&s1.aux.i_rot, s1.nz),
            star2_model: s2.model_number,
            star2_omega_bits: bits(&s2.omega, s2.nz),
            star2_irot_bits: bits(&s2.aux.i_rot, s2.nz),
        });
        self.step_fill_audits.push(StepFillAudit {
            model_number: s1.model_number,
            star1_hits: s1.aux.remesh_omega_storage.uninitialized_fill_hits(),
            star1_last_fill_bits: s1
                .aux
                .remesh_omega_storage
                .last_uninitialized_fill_bits(),
            star2_hits: s2.aux.remesh_omega_storage.uninitialized_fill_hits(),
            star2_last_fill_bits: s2
                .aux
                .remesh_omega_storage
                .last_uninitialized_fill_bits(),
        });
        if let Some(ref dir) = self.save_star_models_dir {
            if s1.model_number == 706 {
                fs::create_dir_all(dir).expect("create snapshot model dir");
                star_write_model(s1, &dir.join("star1_706.mod"))
                    .expect("write star1_706.mod");
                star_write_model(s2, &dir.join("star2_706.mod"))
                    .expect("write star2_706.mod");
            }
        }
    }
}

impl BinaryExtras for DoubleBhRestartExtras {
    fn startup(
        &mut self,
        bin: &mut BinarySystem,
        _restart: bool,
    ) -> BinaryExtrasAction {
        if let Some(fill) = self.uninitialized_fill_override {
            bin.donor.aux.remesh_omega_storage.uninitialized_fill = fill;
            if let BinaryCompanion::Star(ref mut s2) = bin.companion {
                s2.aux.remesh_omega_storage.uninitialized_fill = fill;
            }
        }
        BinaryExtrasAction::KeepGoing
    }

    fn other_wind_msun_yr_with_surface(
        &mut self,
        star: &StarModel,
        _star_idx: usize,
        ignore_rlof_flag: bool,
        l1_erg_s: f64,
        m1_g: f64,
        r1_cm: f64,
        t1_k: f64,
    ) -> Result<Option<f64>, StarError> {
        if ignore_rlof_flag {
            return Ok(Some(0.0));
        }
        let xs = species_frac(star, 0, "h1", 0.7);
        let z_div_z_solar = star.kap_config.zbase / 0.017;
        let w = eval_brott_wind_msun_yr(
            l1_erg_s,
            m1_g,
            r1_cm,
            t1_k,
            xs,
            z_div_z_solar,
        );
        Ok(Some(-w))
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if bin.ignore_rlof_flag {
            let Some(s1) = bin.star_ref(1) else {
                return BinaryExtrasAction::Error(String::from(
                    "missing star 1 during ignore_rlof",
                ));
            };
            let lnuc = compute_power_categories(s1)
                .expect("compute_power_categories")
                .power_nuc_burn
                * LSUN;
            let lsurf = s1.lum[0];
            let thermal = log10((lnuc / lsurf).abs()).abs();
            let s1_age = s1.star_age;
            if thermal < 0.005 && s1_age > 1.0e2 {
                let gap1 = bin.rl_relative_gap_by_star()[0];
                if gap1 > 0.320_819_224 {
                    return BinaryExtrasAction::Terminate(String::from(
                        "extras_binary_finish_step",
                    ));
                }
                if gap1 > 0.0 {
                    bin.apply_extras_control_write("binary_controls", "max_implicit_abs_mdot", &spyres_schema::provenance::ProvenanceValue::float(1.0e-3), "extras:double_bh_x700_restart").expect("extras write");
                    bin.donor.override_controls_with("test", "test setup", |ctl_mut| {
                        ctl_mut.mix_wind.delta_mdot_hard_limit = -1.0;
                    }).unwrap();
                    if let BinaryCompanion::Star(ref mut s2) = bin.companion {
                        s2.override_controls_with("test", "test setup", |ctl_mut| {
                            ctl_mut.mix_wind.delta_mdot_hard_limit = -1.0;
                        }).unwrap();
                    }
                }
                bin.set_ignore_rlof_flag(false);
                bin.apply_extras_control_write("binary_controls", "terminate_if_l2_overflow", &spyres_schema::provenance::ProvenanceValue::Bool(true), "extras:double_bh_x700_restart").expect("extras write");
            } else if thermal > 0.005 || s1_age < 1.0e2 {
                let period_sec = bin.controls.initial_period_in_days * SECDAY;
                if let Err(e) = bin.set_period_eccentricity(period_sec, 0.0) {
                    return BinaryExtrasAction::Error(format!(
                        "set_period_eccentricity failed: {e}"
                    ));
                }
            }
        }
        for s_idx in [1_usize, 2_usize] {
            if let Some(st) = bin.star_ref(s_idx) {
                let h1 =
                    center_avg_x_by_name(st, "h1").expect("center_avg_x h1");
                if h1 > 1.0e-3 {
                    let he_c = center_avg_x_by_name(st, "he4")
                        .expect("center_avg_x he4");
                    let he_s = species_frac(st, 0, "he4", 0.28);
                    if he_c - he_s > 0.2 {
                        return BinaryExtrasAction::Terminate(String::from(
                            "extras_binary_finish_step",
                        ));
                    }
                }
            }
        }
        if bin.point_mass_i == 0 {
            let s1_he = bin.star_ref(1).map_or(1.0, |s| {
                center_avg_x_by_name(s, "he4").expect("center he4")
            });
            let s2_he = bin.star_ref(2).map_or(1.0, |s| {
                center_avg_x_by_name(s, "he4").expect("center he4")
            });
            if s1_he < 1.0e-5 {
                let m1_g = bin.star_masses_g()[0];
                if let Err(e) = bin.set_point_mass_i(1) {
                    return BinaryExtrasAction::Error(format!(
                        "set_point_mass_i(1) failed: {e}"
                    ));
                }
                bin.set_eq_initial_bh_mass(m1_g);
            } else if s2_he < 1.0e-5 {
                let m2_g = bin.star_masses_g()[1];
                if let Err(e) = bin.set_point_mass_i(2) {
                    return BinaryExtrasAction::Error(format!(
                        "set_point_mass_i(2) failed: {e}"
                    ));
                }
                bin.set_eq_initial_bh_mass(m2_g);
            }
        }
        if bin.point_mass_i != 0 {
            let rem_idx = 3 - bin.point_mass_i;
            if bin.star_ref(rem_idx).is_some_and(|s| {
                center_avg_x_by_name(s, "he4").expect("center he4") < 1.0e-5
            }) {
                return BinaryExtrasAction::Terminate(String::from(
                    "extras_binary_finish_step",
                ));
            }
        }
        self.record_snapshot_and_save(bin);
        BinaryExtrasAction::KeepGoing
    }
}

fn stage_x700_photos(dst_dir: &Path) -> PathBuf {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../spyres-binary/tests/data/mesa_26_4_1_photos");
    fs::create_dir_all(dst_dir).expect("create x700 photo staging dir");
    let files = [
        ("b_x700", "double_bh_b_x700"),
        ("1_x700", "double_bh_1_x700"),
        ("2_x700", "double_bh_2_x700"),
    ];
    for (dst_name, src_name) in files {
        let src = data_dir.join(src_name);
        let dst = dst_dir.join(dst_name);
        fs::copy(&src, &dst).unwrap_or_else(|e| {
            panic!("copy {} -> {}: {e}", src.display(), dst.display())
        });
    }
    dst_dir.join("b_x700")
}

fn run_double_bh_x700_restart(
    case_dir: &Path,
    cache_dir: &Path,
    out_dir: &Path,
    photo_b: &Path,
    max_steps_cap: Option<usize>,
    extras: &mut DoubleBhRestartExtras,
) -> BinaryPhotoRestartReport {
    fs::create_dir_all(out_dir).expect("create out_dir");
    spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir,
        || {
            run_binary_test_suite_photo_restart_with_extras(
                case_dir,
                photo_b,
                max_steps_cap,
                BinaryLogsOptions {
                    output_root: Some(out_dir),
                    write_star_logs: true,
                    ..BinaryLogsOptions::default()
                },
                InlistLoadOptions::default(),
                Some("final.mod"),
                None,
                extras,
            )
        },
    )
    .expect("double_bh x700 restart")
}

fn history_rows_after(path: &Path, model_number: usize) -> Vec<String> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read history {}: {e}", path.display()));
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.len() >= 6, "history {} has < 6 lines", path.display());
    let col_idx = lines[5]
        .split_whitespace()
        .position(|name| name == "model_number")
        .expect("model_number column");
    lines[6..]
        .iter()
        .filter_map(|line| {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.is_empty() {
                return None;
            }
            let m: usize = cols[col_idx].parse().expect("parse model_number");
            (m > model_number).then(|| (*line).to_owned())
        })
        .collect()
}

fn assert_history_rows_match_ref(
    ref_path: &Path,
    run_path: &Path,
    photo_model_number: usize,
    expected_rows: usize,
    label: &str,
) {
    let want = history_rows_after(ref_path, photo_model_number);
    let got = history_rows_after(run_path, photo_model_number);
    assert_eq!(
        got.len(),
        expected_rows,
        "{label}: expected {expected_rows} rows, got {}",
        got.len()
    );
    assert_eq!(
        want.len(),
        got.len(),
        "{label}: ref row count {} != run row count {}",
        want.len(),
        got.len()
    );
    for (idx, (w, g)) in want.iter().zip(&got).enumerate() {
        assert_eq!(
            g,
            w,
            "{label} row {} after model {photo_model_number} differs",
            idx + 1
        );
    }
}

fn assert_step_fill_hits_recorded(
    label: &str,
    fill: f64,
    audits: &[StepFillAudit],
) -> u64 {
    assert_eq!(audits.len(), 6);
    let first_audit = &audits[0];
    let final_audit = &audits[5];
    let first_step_fa = first_audit.star1_hits.0 + first_audit.star2_hits.0;
    let final_fa = final_audit.star1_hits.0 + final_audit.star2_hits.0;
    let final_reused = final_audit.star1_hits.1 + final_audit.star2_hits.1;
    assert!(
        first_step_fa > 0,
        "{label}: expected FirstAllocation uninitialized_fill hits at step 701, got {first_audit:?}"
    );
    assert!(
        final_fa > 0 && final_reused > 0,
        "{label}: expected both FirstAllocation and Reused uninitialized_fill hits over steps 701..706, got {final_audit:?}"
    );
    let expected_bits = fill.to_bits();
    for (star_idx, hits, bits) in [
        (1_usize, final_audit.star1_hits, final_audit.star1_last_fill_bits),
        (2_usize, final_audit.star2_hits, final_audit.star2_last_fill_bits),
    ] {
        if hits.0 + hits.1 > 0 {
            assert_eq!(
                bits,
                Some(expected_bits),
                "{label}: star {star_idx} did not record expected fill bits"
            );
        }
    }
    expected_bits
}

#[test]
fn test_double_bh_x700_restart_fill_invariance_past_step_705() {
    let Some(suite_dir) =
        spyres_utils::require_mesa_test_input_path("binary/test_suite")
    else {
        return;
    };
    let case_dir = suite_dir.join("double_bh");
    let tmp = TempDirGuard::new("x700_706");
    let cache_dir = tmp.root.join("rates_cache");
    let photo_b = stage_x700_photos(&tmp.root.join("photos"));

    let fills = [
        ("zero", 0.0_f64),
        ("perturb90", f64::from_bits(0xA5A5_A5A5_A5A5_A5A5)),
        ("perturb170", f64::from_bits(0x5555_5555_5555_5555)),
    ];
    let mut outputs: Vec<(&str, PathBuf, Vec<StepRotSnapshot>, u64)> =
        Vec::new();
    for (label, fill) in fills {
        let out_dir = tmp.root.join(format!("out_{label}"));
        let mut extras =
            DoubleBhRestartExtras::new(Some(fill), true, Some(out_dir.clone()));
        let rep = run_double_bh_x700_restart(
            &case_dir,
            &cache_dir,
            &out_dir,
            &photo_b,
            Some(6),
            &mut extras,
        );
        assert_eq!(rep.photo_model_number, 700);
        assert_eq!(rep.report.total_steps, 6);
        assert_eq!(rep.report.termination_code, "MaxStepsCap");
        assert_eq!(extras.step_rot_snapshots.len(), 6);
        assert_eq!(extras.step_rot_snapshots[0].star1_model, 701);
        assert_eq!(extras.step_rot_snapshots[5].star1_model, 706);
        assert_eq!(extras.step_rot_snapshots[5].star2_model, 706);
        let expected_bits =
            assert_step_fill_hits_recorded(label, fill, &extras.step_fill_audits);
        assert!(out_dir.join("star1_706.mod").is_file());
        assert!(out_dir.join("star2_706.mod").is_file());
        outputs.push((label, out_dir, extras.step_rot_snapshots, expected_bits));
    }

    assert_ne!(outputs[0].3, outputs[1].3);
    assert_ne!(outputs[1].3, outputs[2].3);
    let base_out = &outputs[0].1;
    let base_snaps = &outputs[0].2;
    let rels = [
        ("binary_history.data", 2_usize), // step 705 (interval=5) + step 706 (MaxStepsCap)
        ("LOGS1/history.data", 6_usize),
        ("LOGS2/history.data", 6_usize),
    ];
    for (label, out_dir, snaps, _) in outputs.iter().skip(1) {
        assert_eq!(
            snaps, base_snaps,
            "per-step omega/i_rot bits differed between fill=0.0 and {label}"
        );
        for mod_name in ["star1_706.mod", "star2_706.mod"] {
            assert_eq!(
                fs::read(out_dir.join(mod_name)).expect("read saved 706.mod"),
                fs::read(base_out.join(mod_name)).expect("read base 706.mod"),
                "{mod_name} bytes differed between fill=0.0 and {label}"
            );
        }
        for (rel, expected_rows) in rels {
            let want = history_rows_after(&base_out.join(rel), 700);
            let got = history_rows_after(&out_dir.join(rel), 700);
            assert_eq!(
                want.len(),
                expected_rows,
                "{rel} expected {expected_rows} rows after 700, got {}",
                want.len()
            );
            assert_eq!(
                got, want,
                "{rel} rows differed between fill=0.0 and {label}"
            );
        }
    }
}

#[test]
fn test_double_bh_x700_full_restart_matches_mesa_26_4_1_bit_identically() {
    let Some(suite_dir) =
        spyres_utils::require_mesa_test_input_path("binary/test_suite")
    else {
        return;
    };
    let Some(ref_final_mod) =
        require_mesa_history_path("runs/binary/double_bh/final.mod")
    else {
        return;
    };
    let ref_bin_hist =
        require_mesa_history_path("runs/binary/double_bh/binary_history.data")
            .expect("binary_history.data");
    let ref_logs1 =
        require_mesa_history_path("runs/binary/double_bh/LOGS1/history.data")
            .expect("LOGS1/history.data");
    let ref_logs2 =
        require_mesa_history_path("runs/binary/double_bh/LOGS2/history.data")
            .expect("LOGS2/history.data");

    let case_dir = suite_dir.join("double_bh");
    let tmp = TempDirGuard::new("x700_full");
    let cache_dir = tmp.root.join("rates_cache");
    let out_dir = tmp.root.join("out");
    let photo_b = stage_x700_photos(&tmp.root.join("photos"));

    let mut extras = DoubleBhRestartExtras::new(None, false, None);
    let rep = run_double_bh_x700_restart(
        &case_dir,
        &cache_dir,
        &out_dir,
        &photo_b,
        None,
        &mut extras,
    );
    assert!(
        rep.report.passed,
        "x700 full restart failed: {:?}",
        rep.report
    );
    assert_eq!(rep.photo_model_number, 700);
    assert_eq!(rep.report.total_steps, 322);
    assert_eq!(rep.report.termination_code, "extras_binary_finish_step");

    let saved_mod = rep.saved_model_path.expect("saved final.mod path");
    let actual_sha =
        compute_sha256_file(&saved_mod).expect("sha256 actual final.mod");
    assert_eq!(actual_sha, EXPECTED_MESA_FINAL_MOD_SHA256);
    assert_eq!(
        fs::read(&saved_mod).expect("read actual final.mod"),
        fs::read(&ref_final_mod).expect("read MESA final.mod"),
        "final.mod bytes differ from MESA 26.4.1"
    );

    let bin_hist = rep.history_path.expect("restarted binary_history.data");
    let s1_hist = rep
        .star1_history_path
        .expect("restarted LOGS1/history.data");
    let s2_hist = rep
        .star2_history_path
        .expect("restarted LOGS2/history.data");
    assert_history_rows_match_ref(
        &ref_bin_hist,
        &bin_hist,
        700,
        65,
        "binary_history.data",
    );
    assert_history_rows_match_ref(
        &ref_logs1,
        &s1_hist,
        700,
        187,
        "LOGS1/history.data",
    );
    assert_history_rows_match_ref(
        &ref_logs2,
        &s2_hist,
        700,
        322,
        "LOGS2/history.data",
    );
}
