// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests and stage-by-stage comparisons for
//! `StartSource::SavedMod` (`STAR_START=mod`, `#2205`).

use std::path::{Path, PathBuf};

use spyres_next_engine::mesh::Mesh;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::State;
use spyres_next_engine::transport::Transport;
use spyres_next_lab::intake::start::{
    initial_dt_for_mod, validate_saved_mod_start,
};
use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::consts::FOUR_PI;
use spyres_next_star::conv_speed;
use spyres_next_star::element_diffusion::transport::MixingAndDiffusion;
use spyres_next_star::init_mod::load_mod_file;
use spyres_next_star::run::{
    evolve, load_speeds, load_start_for, wind_mass_rate, Micro,
};
use spyres_next_star::species::Species;
use spyres_next_star::wind_mesh::WindMesh;

/// The declared replacements of `timing`'s inlist, handed to `star_run`
/// openly: without them the run stops (`#2432`).
const TIMING_DECLARATION: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/history_harness/replacements/star/timing.toml"
);

struct CaseSpec {
    label: &'static str,
    case: &'static str,
    header: &'static str,
    capture_sub: &'static str,
    model: u64,
}

const ALLOWED_MOD_CASES: &[CaseSpec] = &[
    CaseSpec {
        label: "timing",
        case: "timing",
        header: "inlist_timing_header",
        capture_sub: "star/timing/p1_steps",
        model: 1,
    },
    CaseSpec {
        label: "1.3M_ms_high_Z",
        case: "1.3M_ms_high_Z",
        header: "inlist_1.3M_ms_high_Z_header",
        capture_sub: "star/1.3M_ms_high_Z/p1_start",
        model: 1,
    },
    CaseSpec {
        label: "1.5M_with_diffusion",
        case: "1.5M_with_diffusion",
        header: "inlist_1.5M_with_diffusion_header",
        capture_sub: "star/1.5M_with_diffusion/p1_start",
        model: 1,
    },
    CaseSpec {
        label: "16M_predictive_mix",
        case: "16M_predictive_mix",
        header: "inlist_16M_predictive_mix_header",
        capture_sub: "star/16M_predictive_mix/p1_start",
        model: 11,
    },
    CaseSpec {
        label: "12M_p4",
        case: "12M_pre_ms_to_core_collapse",
        header: "inlist_to_end_core_c_burn_header",
        capture_sub: "star/12M_pre_ms_to_core_collapse/p4_start",
        model: 1217,
    },
    CaseSpec {
        label: "12M_p5",
        case: "12M_pre_ms_to_core_collapse",
        header: "inlist_to_lgTmax_header",
        capture_sub: "star/12M_pre_ms_to_core_collapse/p5_start",
        model: 1521,
    },
    CaseSpec {
        label: "12M_p1",
        case: "12M_pre_ms_to_core_collapse",
        header: "inlist_to_cc_header",
        capture_sub: "star/12M_pre_ms_to_core_collapse/p1_start",
        model: 2592,
    },
    CaseSpec {
        label: "20M_p1",
        case: "20M_pre_ms_to_core_collapse",
        header: "inlist_to_cc_header",
        capture_sub: "star/20M_pre_ms_to_core_collapse/p1_start",
        model: 2099,
    },
];

fn mesa_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn captures_root() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SPYRES_LAB_CAPTURES") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    if let Ok(p) = std::env::var("SPYRES_CAPTURES_ROOT") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_LAB_CAPTURES / SPYRES_CAPTURES_ROOT unset (or set SPYRES_REQUIRE_ZERO_SKIPS=0)"
    );
    None
}

fn header_path(spec: &CaseSpec) -> PathBuf {
    mesa_dir()
        .join("star/test_suite")
        .join(spec.case)
        .join(spec.header)
}

fn capture_call_dt(cap_dir: &Path, model: u64) -> f64 {
    let text = std::fs::read_to_string(cap_dir.join("stepdump.txt"))
        .expect("read stepdump.txt");
    for line in text.lines() {
        let mut w = line.split_whitespace();
        if w.next() != Some("CALL") {
            continue;
        }
        let _stage = w.next();
        let Ok(m) = w.next().unwrap_or("").parse::<u64>() else {
            continue;
        };
        if m != model {
            continue;
        }
        let dt_tok = w.next().expect("CALL dt token");
        let bits = u64::from_str_radix(dt_tok, 16)
            .unwrap_or_else(|e| panic!("bad hex dt '{dt_tok}': {e}"));
        return f64::from_bits(bits);
    }
    panic!("no CALL line for model {model} in {}", cap_dir.display());
}

fn max_diff(a: &[f64], b: &[f64]) -> (f64, f64, bool) {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut abs_max = 0.0_f64;
    let mut rel_max = 0.0_f64;
    let mut bit_eq = true;
    for (&x, &y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            bit_eq = false;
        }
        let d = (x - y).abs();
        let r = d / y.abs().max(1.0e-300);
        abs_max = abs_max.max(d);
        rel_max = rel_max.max(r);
    }
    (abs_max, rel_max, bit_eq)
}

fn max_diff_x(a: &State, b: &State) -> (f64, f64, bool) {
    assert_eq!(a.x.n_species(), b.x.n_species());
    assert_eq!(a.n_zones(), b.n_zones());
    let mut abs_max = 0.0_f64;
    let mut rel_max = 0.0_f64;
    let mut bit_eq = true;
    for s in 0..a.x.n_species() {
        for k in 0..a.n_zones() {
            let x = a.x.get(s, k);
            let y = b.x.get(s, k);
            if x.to_bits() != y.to_bits() {
                bit_eq = false;
            }
            let d = (x - y).abs();
            let r = d / y.abs().max(1.0e-300);
            abs_max = abs_max.max(d);
            rel_max = rel_max.max(r);
        }
    }
    (abs_max, rel_max, bit_eq)
}

fn dm_div_dv_ln_rho(s: &State) -> Vec<f64> {
    let nz = s.n_zones();
    (0..nz)
        .map(|k| {
            let r_out = Exact::exp(s.ln_r[k]);
            let r_in = if k + 1 < nz {
                Exact::exp(s.ln_r[k + 1])
            } else {
                s.inner.r
            };
            let dv =
                (FOUR_PI / 3.0) * (r_out * r_out * r_out - r_in * r_in * r_in);
            (s.dm[k] / dv).ln()
        })
        .collect()
}

fn vc_of(s: &State) -> Option<&[f64]> {
    s.field(conv_speed::MLT_VC).map(|f| f.values.as_slice())
}

fn print_state_diff_clean(
    tag: &str,
    got: &State,
    want: &State,
    want_vc: Option<&[f64]>,
) {
    let (adm, rdm, bdm) = max_diff(&got.dm, &want.dm);
    let (arho, rrho, brho) = max_diff(&got.ln_rho, &want.ln_rho);
    let (at, rt, bt) = max_diff(&got.ln_t, &want.ln_t);
    let (ar, rr, br) = max_diff(&got.ln_r, &want.ln_r);
    let (al, rl, bl) = max_diff(&got.lum, &want.lum);
    let (ax, rx, bx) = max_diff_x(got, want);
    let vel_s = match (&got.vel, &want.vel) {
        (Some(gv), Some(wv)) => {
            let (a, r, b) = max_diff(gv, wv);
            format!("abs={a:.3e}/rel={r:.3e} eq={b}")
        }
        (None, None) => "both None".to_owned(),
        _ => "mismatch".to_owned(),
    };
    let vc_s = match (vc_of(got), want_vc) {
        (Some(gv), Some(wv)) if gv.len() == wv.len() => {
            let (a, r, b) = max_diff(gv, wv);
            format!("abs={a:.3e}/rel={r:.3e} eq={b}")
        }
        (None, None) => "both None".to_owned(),
        _ => "absent/len mismatch".to_owned(),
    };
    println!(
        "  [{tag}] dm=({adm:.3e}/{rdm:.3e} eq={bdm}) ln_rho=({arho:.3e}/{rrho:.3e} eq={brho}) \
         ln_t=({at:.3e}/{rt:.3e} eq={bt}) ln_r=({ar:.3e}/{rr:.3e} eq={br}) \
         lum=({al:.3e}/{rl:.3e} eq={bl}) x=({ax:.3e}/{rx:.3e} eq={bx}) \
         vel=[{vel_s}] mlt_vc=[{vc_s}]"
    );
}

#[test]
fn decision2_step1_dt_matches_capture_bit_for_bit() {
    let Some(root) = captures_root() else { return };
    let mesa = mesa_dir();
    let mut diffs = Vec::new();
    for spec in ALLOWED_MOD_CASES {
        let cap_dir = root.join(spec.capture_sub);
        let c = CaseConfig::read(&header_path(spec), &mesa).expect("read case");
        let mod_spec =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
                .unwrap_or_else(|e| panic!("{}: {e}", spec.label));
        let sp = Species::of_net_name(&c.config.net_name).expect("species");
        let loaded = load_mod_file(&mod_spec.path, &sp, &mod_spec.overrides)
            .unwrap_or_else(|e| panic!("{}: {e}", spec.label));
        let got_dt = initial_dt_for_mod(&loaded, &c.config.mesa_controls);
        let want_dt = capture_call_dt(&cap_dir, spec.model);
        let eq = got_dt.to_bits() == want_dt.to_bits();
        println!(
            "DT {:20} m={:4} got={:.16e} ({:016X}) want={:.16e} ({:016X}) bit_eq={eq}",
            spec.label,
            spec.model,
            got_dt,
            got_dt.to_bits(),
            want_dt,
            want_dt.to_bits()
        );
        if !eq {
            diffs.push((spec.label, got_dt, want_dt));
        }
    }
    assert!(
        diffs.is_empty(),
        "step-1 dt mismatch on {} case(s): {diffs:?}",
        diffs.len()
    );
}

#[test]
fn decision3_presolver_stage_diff_table() {
    let Some(root) = captures_root() else { return };
    let mesa = mesa_dir();
    for spec in ALLOWED_MOD_CASES {
        let cap_dir = root.join(spec.capture_sub);
        let c = CaseConfig::read(&header_path(spec), &mesa).expect("read case");
        let mod_spec =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
                .unwrap_or_else(|e| panic!("{}: {e}", spec.label));
        let sp = Species::of_net_name(&c.config.net_name).expect("species");
        let mut loaded =
            load_mod_file(&mod_spec.path, &sp, &mod_spec.overrides)
                .unwrap_or_else(|e| panic!("{}: {e}", spec.label));
        let dt = capture_call_dt(&cap_dir, spec.model);
        loaded.state.dt = dt;
        let cap_state =
            load_start_for(&cap_dir, spec.model, &sp).expect("load_start_for");
        let cap_vc = load_speeds(&cap_dir, spec.model).ok();
        println!(
            "=== {} (m={}, net={}, nz={}, diff={}, winds={:?}) ===",
            spec.label,
            spec.model,
            c.config.net_name,
            loaded.state.n_zones(),
            c.config.diffusion.is_some(),
            c.config.wind_mass_rule
        );
        print_state_diff_clean(
            "raw_mod",
            &loaded.state,
            &cap_state,
            cap_vc.as_deref(),
        );
        let (ad, rd, bd) =
            max_diff(&cap_state.ln_rho, &dm_div_dv_ln_rho(&cap_state));
        println!("  [cap.ln_rho vs dm/dV] abs={ad:.3e} rel={rd:.3e} eq={bd}");
        if let Ok(Some(rate)) = wind_mass_rate(&c.config, &loaded.state, &sp) {
            let mut after_wind = loaded.state.clone();
            let mut wind = WindMesh::new(c.config.wind_engine_remap)
                .with_rule(c.config.wind_mass_rule);
            let mut work = CostCounters::default();
            let dm = rate.mdot * dt;
            if dm != 0.0 {
                <WindMesh as Mesh<Exact>>::change_mass(
                    &mut wind,
                    &mut after_wind,
                    dm,
                    &rate,
                    &mut work,
                )
                .unwrap_or_else(|e| panic!("{}: wind: {e}", spec.label));
                print_state_diff_clean(
                    "after_wind",
                    &after_wind,
                    &cap_state,
                    cap_vc.as_deref(),
                );
            }
        }
        if c.config.diffusion.is_some() {
            let micro = Micro::new(&c.config)
                .unwrap_or_else(|e| panic!("{}: Micro::new: {e}", spec.label));
            let (derived, _) = micro
                .evaluate(&loaded.state)
                .unwrap_or_else(|e| panic!("{}: evaluate: {e}", spec.label));
            let mut comps =
                c.config.components(micro.eos, micro.kap, micro.net);
            let mut after_settling = loaded.state.clone();
            let mut work = CostCounters::default();
            <MixingAndDiffusion as Transport<Exact>>::split_step(
                &mut comps.transport,
                &mut after_settling,
                &derived,
                &StepProducts::default(),
                dt,
                &mut work,
            )
            .unwrap_or_else(|e| panic!("{}: split_step: {e}", spec.label));
            print_state_diff_clean(
                "after_settling",
                &after_settling,
                &cap_state,
                cap_vc.as_deref(),
            );
            println!("  [per-species raw_mod -> after_settling vs cap_state]");
            let mut raw_max_x = 0.0_f64;
            let mut set_max_x = 0.0_f64;
            for (si, sname) in sp.names().iter().enumerate() {
                let mut r_abs = 0.0_f64;
                let mut r_rel = 0.0_f64;
                let mut r_k = 0usize;
                let mut s_abs = 0.0_f64;
                let mut s_rel = 0.0_f64;
                let mut s_k = 0usize;
                for k in 0..cap_state.n_zones() {
                    let want = cap_state.x.get(si, k);
                    let d_raw = (loaded.state.x.get(si, k) - want).abs();
                    if d_raw > r_abs {
                        r_abs = d_raw;
                        r_rel = d_raw / want.abs().max(1.0e-300);
                        r_k = k;
                    }
                    let d_set = (after_settling.x.get(si, k) - want).abs();
                    if d_set > s_abs {
                        s_abs = d_set;
                        s_rel = d_set / want.abs().max(1.0e-300);
                        s_k = k;
                    }
                }
                raw_max_x = raw_max_x.max(r_abs);
                set_max_x = set_max_x.max(s_abs);
                println!(
                    "    {sname:6}: raw_max=({r_abs:.3e}/{r_rel:.3e} @k={r_k:4})  after_settling=({s_abs:.3e}/{s_rel:.3e} @k={s_k:4})"
                );
            }
            let h1_i = sp.index("h1").expect("h1");
            println!("  [diag h1 near k=323 (surface convection base)]");
            for k in 319..=327 {
                println!(
                    "    k={k:4}: raw={:.6e}  after={:.6e}  cap={:.6e}  after-cap={:+.3e}",
                    loaded.state.x.get(h1_i, k),
                    after_settling.x.get(h1_i, k),
                    cap_state.x.get(h1_i, k),
                    after_settling.x.get(h1_i, k) - cap_state.x.get(h1_i, k),
                );
            }
            assert!(
                set_max_x < 0.25 * raw_max_x,
                "{}: expected after_settling max|dX| ({set_max_x:.3e}) < 0.25 * raw_mod ({raw_max_x:.3e})",
                spec.label
            );
        }
    }
}

#[test]
fn decision4_saved_mod_validation_and_refusals() {
    let mesa = mesa_dir();
    // 20M_z2m2_high_rotation starts from its saved model with its metals
    // scaled to new_Z (change_initial_Z, set_z) and rotation turned on near
    // the ZAMS (near_zams_relax_omega_div_omega_crit).
    let h_rot = mesa
        .join("star/test_suite/20M_z2m2_high_rotation/inlist_to_end_core_he_burn_header");
    let c_rot = CaseConfig::read(&h_rot, &mesa).expect("read 20M rot");
    let spec = validate_saved_mod_start(
        &c_rot.report,
        c_rot.start_model.as_ref(),
        false,
    )
    .expect("20M_z2m2_high_rotation starts from 20M.mod");
    assert_eq!(spec.overrides.new_z, Some(0.02));
    let keys = c_rot.report.refused_keys();
    for k in [
        "change_initial_z",
        "near_zams_relax_omega_div_omega_crit",
        "new_rotation_flag",
    ] {
        assert!(!keys.contains(k), "{k} refused: {keys:?}");
    }
    let nz = c_rot
        .config
        .rotation_run
        .as_ref()
        .and_then(|r| r.near_zams)
        .expect("near-ZAMS rotation start");
    assert_eq!(nz.num_steps, 50);

    // Scratch-case refusals: new_z, relax_initial_*, near_zams_relax_*,
    // create_pre_main_sequence_model, create_initial_model, create_rsp_model,
    // missing .mod file.
    let tmp = std::env::temp_dir()
        .join(format!("spyres-saved-mod-val-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("src")).expect("mkdir");
    std::fs::write(tmp.join("src/run_star_extras.f90"), "! no rotation\n")
        .expect("write extras");
    let mod_src = mesa.join("star/test_suite/timing/standard_zams.mod");
    std::fs::copy(&mod_src, tmp.join("ok.mod")).expect("copy mod");

    let check_refused = |tag: &str, body: &str, needle: &str| {
        let p = tmp.join(format!("inlist_{tag}"));
        std::fs::write(&p, format!("{body}&controls\n/\n")).expect("write");
        let c = CaseConfig::read(&p, &mesa).expect("read scratch");
        let err =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
                .unwrap_err();
        assert!(
            err.contains(needle),
            "{tag}: expected '{needle}' in '{err}'"
        );
    };
    // change_initial_Z on a saved model scales its metals to new_Z.
    {
        let p = tmp.join("inlist_new_z");
        std::fs::write(
            &p,
            "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  change_initial_z = .true.\n  new_z = 0.01\n/\n&controls\n/\n",
        )
        .expect("write");
        let c = CaseConfig::read(&p, &mesa).expect("read new_z");
        let spec =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
                .expect("change_initial_z on a saved model");
        assert_eq!(spec.overrides.new_z, Some(0.01));
    }
    // relax_initial_mass runs from a saved model, but not without its
    // target: MESA's default new_mass = -1 is no mass.
    let p = tmp.join("inlist_relax");
    std::fs::write(
        &p,
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  relax_initial_mass = .true.\n/\n&controls\n/\n",
    )
    .expect("write");
    let err = CaseConfig::read(&p, &mesa)
        .err()
        .expect("relax_initial_mass without new_mass must be refused");
    assert!(err.to_string().contains("new_mass"), "{err}");
    // relax_initial_z runs from a saved model, but not without a valid
    // target: MESA's default new_z = -1 is outside [0, 1].
    let p_rz = tmp.join("inlist_relax_z");
    std::fs::write(
        &p_rz,
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  relax_initial_z = .true.\n/\n&controls\n/\n",
    )
    .expect("write");
    let err_rz = CaseConfig::read(&p_rz, &mesa)
        .err()
        .expect("relax_initial_z without new_z must be refused");
    assert!(err_rz.to_string().contains("new_z"), "{err_rz}");
    std::fs::write(
        tmp.join("inlist_near_zams_nonzero"),
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  near_zams_relax_omega_div_omega_crit = .true.\n  new_omega_div_omega_crit = 0.3\n/\n&controls\n/\n",
    )
    .expect("write");
    // near_zams_relax_omega_div_omega_crit = .true. with zero target and
    // rotation off is a no-op (Class::InertByCase) and must be accepted.
    {
        let p = tmp.join("inlist_near_zams_zero");
        std::fs::write(
            &p,
            "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  near_zams_relax_omega_div_omega_crit = .true.\n  new_omega_div_omega_crit = 0.0\n/\n&controls\n/\n",
        )
        .expect("write");
        let c = CaseConfig::read(&p, &mesa).expect("read near_zams_zero");
        let line = c
            .report
            .lines
            .iter()
            .find(|l| l.name == "near_zams_relax_omega_div_omega_crit")
            .expect("near_zams line");
        assert!(
            matches!(
                line.class,
                spyres_next_lab::intake::Class::InertByCase(_)
            ),
            "expected InertByCase, got {:?}",
            line.class
        );
        validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
            .expect("near_zams_zero must be accepted");
    }
    // near_zams_relax_omega_div_omega_crit with a nonzero target is the
    // near-ZAMS rotation start: honoured by intake and by
    // validate_saved_mod_start.
    {
        let p = tmp.join("inlist_near_zams_nonzero");
        let c = CaseConfig::read(&p, &mesa).expect("read near_zams_nonzero");
        let line = c
            .report
            .lines
            .iter()
            .find(|l| l.name == "near_zams_relax_omega_div_omega_crit")
            .expect("near_zams nonzero line");
        assert!(
            matches!(line.class, spyres_next_lab::intake::Class::Honoured(_)),
            "expected Honoured, got {:?}",
            line.class
        );
        validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
            .expect("near-ZAMS rotation start from a saved model");
    }
    // Real 12M_pre_ms_to_core_collapse headers must agree with scoreboard:
    // near_zams_relax_omega_div_omega_crit is InertByCase (zero target).
    for hdr in ["inlist_to_zams_header", "inlist_to_end_core_he_burn_header"] {
        let p = mesa
            .join("star/test_suite/12M_pre_ms_to_core_collapse")
            .join(hdr);
        let c = CaseConfig::read(&p, &mesa).expect("read 12M");
        let line = c
            .report
            .lines
            .iter()
            .find(|l| l.name == "near_zams_relax_omega_div_omega_crit")
            .unwrap_or_else(|| panic!("{hdr}: missing near_zams line"));
        assert!(
            matches!(
                line.class,
                spyres_next_lab::intake::Class::InertByCase(_)
            ),
            "{hdr}: expected InertByCase, got {:?}",
            line.class
        );
        assert!(
            !c.report
                .refused_keys()
                .contains("near_zams_relax_omega_div_omega_crit"),
            "{hdr}: unexpectedly refused"
        );
        if let Err(err) =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
        {
            assert!(
                !err.contains("near_zams_relax_omega_div_omega_crit"),
                "{hdr}: validate_saved_mod_start refused near_zams: {err}"
            );
        }
    }
    check_refused(
        "pre_ms",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n",
        "create_pre_main_sequence_model",
    );
    check_refused(
        "init_m",
        "&star_job\n  create_initial_model = .true.\n/\n",
        "create_initial_model",
    );
    check_refused(
        "rsp",
        "&star_job\n  create_rsp_model = .true.\n/\n",
        "create_rsp_model",
    );
    check_refused(
        "missing",
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'nope.mod'\n/\n",
        "nope.mod",
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn saved_mod_start_smoke_timing_and_1p3m_no_double_first_step() {
    let mesa = mesa_dir();
    for spec in &ALLOWED_MOD_CASES[..2] {
        let c = CaseConfig::read(&header_path(spec), &mesa).expect("read");
        let mod_spec =
            validate_saved_mod_start(&c.report, c.start_model.as_ref(), false)
                .expect("valid mod start");
        let sp = Species::of_net_name(&c.config.net_name).expect("species");
        let mut loaded =
            load_mod_file(&mod_spec.path, &sp, &mod_spec.overrides)
                .expect("load mod");
        assert_eq!(loaded.state.model_number, 0);
        let dt = initial_dt_for_mod(&loaded, &c.config.mesa_controls);
        loaded.state.dt = dt;
        let mut cfg = c.config.clone();
        cfg.schedule = vec![dt];
        let out = evolve::<Exact>(&cfg, loaded.state, -1.0, 1, |_, _, _| {})
            .unwrap_or_else(|e| panic!("{}: evolve: {e}", spec.label));
        assert_eq!(out.steps.len(), 1, "{}", spec.label);
        assert_eq!(
            out.final_state.model_number, 1,
            "{}: expected first accepted model 1 (no double first step)",
            spec.label
        );
    }
}

#[test]
fn star_run_default_start_uses_mod_and_respects_overrides() {
    let mesa = mesa_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let header = mesa.join("star/test_suite/timing/inlist_timing_header");
    let tmp = std::env::temp_dir().join(format!(
        "spyres-star-run-default-mod-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // 1. STAR_START unset, dir = "-", control, 1 step -> runs from .mod.
    let out1 = tmp.join("mod_default");
    std::fs::create_dir_all(&out1).expect("mkdir out1");
    let st1 = std::process::Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .args(["-", out1.to_str().expect("out1"), "control", "1"])
        .output()
        .expect("run star_run default mod");
    assert!(
        st1.status.success(),
        "default mod failed: {}",
        String::from_utf8_lossy(&st1.stderr)
    );
    let run_txt =
        std::fs::read_to_string(out1.join("run.txt")).expect("run.txt");
    assert!(
        run_txt.contains("saved model"),
        "expected 'saved model' in run.txt:\n{run_txt}"
    );
    let hist = std::fs::read_to_string(out1.join("LOGS/history.data"))
        .expect("history.data");
    assert!(
        hist.lines()
            .any(|l| l.split_whitespace().next() == Some("1")),
        "expected model 1 in history.data:\n{hist}"
    );

    // 2. Explicit STAR_START=capture with nonexistent dir -> missing capture.
    let out2 = tmp.join("explicit_capture");
    let st2 = std::process::Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env("STAR_START", "capture")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .args([
            "/nonexistent-capture",
            out2.to_str().expect("out2"),
            "control",
            "1",
        ])
        .output()
        .expect("run star_run explicit capture");
    assert!(!st2.status.success());
    let err2 = String::from_utf8_lossy(&st2.stderr);
    assert!(
        err2.contains("cannot be read")
            && err2.contains("/nonexistent-capture"),
        "unexpected stderr: {err2}"
    );

    // 3. STAR_START_LATE=1 with STAR_START unset -> defaults to capture.
    let out3 = tmp.join("late_default_capture");
    let st3 = std::process::Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env_remove("STAR_START")
        .env("STAR_START_LATE", "1")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .args([
            "/nonexistent-capture",
            out3.to_str().expect("out3"),
            "control",
            "1",
        ])
        .output()
        .expect("run star_run late capture");
    assert!(!st3.status.success());
    let err3 = String::from_utf8_lossy(&st3.stderr);
    assert!(
        err3.contains("cannot be read")
            && !err3.contains("cannot be used with STAR_START=mod"),
        "unexpected stderr: {err3}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn star_run_zams_start_dispatch_and_refusals() {
    let mesa = mesa_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let header = mesa.join("star/test_suite/timing/inlist_timing_header");
    let tmp = std::env::temp_dir()
        .join(format!("spyres-star-run-zams-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // 1. STAR_START=zams with STAR_START_LATE=1 is refused.
    let out1 = tmp.join("zams_late");
    let st1 = std::process::Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .env("STAR_START", "zams")
        .env("STAR_START_LATE", "1")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .args(["-", out1.to_str().expect("out1"), "control", "1"])
        .output()
        .expect("run star_run zams late");
    assert!(!st1.status.success());
    let err1 = String::from_utf8_lossy(&st1.stderr);
    assert!(
        err1.contains("STAR_START_LATE") && err1.contains("STAR_START=zams"),
        "unexpected stderr: {err1}"
    );

    // 2. STAR_START=zams on a case with load_saved_model = .true. refuses by name.
    let out2 = tmp.join("zams_on_mod");
    let st2 = std::process::Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .env("STAR_START", "zams")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .args(["-", out2.to_str().expect("out2"), "control", "1"])
        .output()
        .expect("run star_run zams on mod");
    assert!(!st2.status.success());
    let err2 = String::from_utf8_lossy(&st2.stderr);
    assert!(
        err2.contains("STAR_START=zams") && err2.contains("load_saved_model"),
        "unexpected stderr: {err2}"
    );

    // 3. STAR_START=zams with out-of-range initial_mass refuses naming do_relax_mass.
    let bad_dir = tmp.join("zams_bad_mass_case");
    std::fs::create_dir_all(bad_dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        bad_dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template extras");
    std::fs::write(
        bad_dir.join("inlist_zams_bad"),
        "&star_job\n/\n&eos\n/\n&kap\nZbase = 0.02\n/\n&controls\ninitial_mass = 0.05d0\n/\n",
    )
    .expect("write inlist");
    let out3 = tmp.join("zams_bad_mass_out");
    let st3 = std::process::Command::new(bin)
        .env("STAR_INLISTS", bad_dir.join("inlist_zams_bad"))
        .env("STAR_START", "zams")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env("MESA_DIR", &mesa)
        .args(["-", out3.to_str().expect("out3"), "control", "1"])
        .output()
        .expect("run star_run zams bad mass");
    assert!(!st3.status.success());
    let err3 = String::from_utf8_lossy(&st3.stderr);
    assert!(err3.contains("do_relax_mass"), "unexpected stderr: {err3}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn star_run_cli_relax_mass_alias_parses_and_requires_new_mass() {
    let mesa = mesa_dir();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir().join(format!(
        "spyres-star-run-relax-mass-alias-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let case_dir = tmp.join("case");
    std::fs::create_dir_all(case_dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/timing/src/run_star_extras.f90"),
        case_dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template extras");
    std::fs::write(case_dir.join("ok.mod"), "dummy").expect("write mod");
    std::fs::write(
        case_dir.join("inlist_relax_mass"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'ok.mod'\n\
           relax_mass = .true.\n\
         /\n\
         &eos\n/\n&kap\nZbase = 0.02\n/\n&controls\n/\n",
    )
    .expect("write inlist");
    let out = tmp.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    let st = std::process::Command::new(bin)
        .env("STAR_INLISTS", case_dir.join("inlist_relax_mass"))
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("out"), "control", "1"])
        .output()
        .expect("run star_run relax_mass alias");
    let err = String::from_utf8_lossy(&st.stderr);
    assert!(!st.status.success(), "missing new_mass must fail");
    assert!(
        err.contains("new_mass"),
        "expected relax_mass alias to require new_mass: {err}"
    );
    assert!(!err.contains("CFG_RECEIPT_"), "{err}");
    assert!(!err.contains("does not support"), "{err}");
    let _ = std::fs::remove_dir_all(&tmp);
}
