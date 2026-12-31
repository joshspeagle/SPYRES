// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation settings in runs where rotation never turns on (`#2225`,
//! rotation plan slice S0).
//!
//! The rule: a rotation setting is inert when no setting, hook, extras
//! call or start model turns rotation on; otherwise it is refused by name,
//! except when the engine evolves rotation (`change_rotation_flag` or
//! `change_initial_rotation_flag` with `new_rotation_flag` the only
//! triggers): then each setting it ports is honoured and fills the run's
//! rotation settings, and any other is refused by name.
//! Each way rotation turns on in MESA `26.4.1` gets its own test on a
//! scratch case. The oracle for the rule's verdict on real cases uses the
//! allowed cases only, `12M_pre_ms_to_core_collapse` and
//! `20M_pre_ms_to_core_collapse` (part `inlist_to_cc_header`):
//!
//! * MESA `26.4.1`'s own saved models of the case carry no rotation
//!   (`SPYRES_MESA_RUNS`, the stored reference runs, `<root>/star/<case>`);
//! * the frozen engine's run of the part keeps rotation off: its history
//!   has `surf_avg_omega` and `surf_avg_omega_crit` 0 on every row
//!   (`SPYRES_LAB_CAPTURES`, `<root>/star/<case>/p1_*/trace/LOGS`; MESA
//!   sets `omega_crit` only with rotation, `hydro_rotation.f90:588-739`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_next_lab::intake::rotation::{
    model_rotates, INERT_PREFIX, START_KEY, ZERO_PREFIX,
};
use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_star::relax_omega::OmegaTarget;

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

/// The settings both allowed cases refused before this rule (scoreboard,
/// head 403fdf31f).
const CASE_ROTATION_SETTINGS: &[&str] = &[
    "am_d_mix_factor",
    "am_nu_visc_factor",
    "change_d_omega_flag",
    "d_es_factor",
    "d_gsf_factor",
    "d_sh_factor",
    "d_ssi_factor",
    "d_st_factor",
    "new_d_omega_flag",
];

const ALLOWED_NON_ROTATING: &[&str] =
    &["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"];

fn env_dir(var: &str) -> Option<PathBuf> {
    if let Ok(d) = std::env::var(var) {
        return Some(d.into());
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{var} unset: set it, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {var} unset");
    None
}

fn class_of<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.name == name)
        .unwrap_or_else(|| panic!("{name} not in the report"))
        .class
}

fn inert(c: &CaseConfig, name: &str) -> bool {
    matches!(class_of(c, name), Class::InertByCase(w) if w.starts_with(INERT_PREFIX))
}

fn refused(c: &CaseConfig, name: &str) -> Option<String> {
    match class_of(c, name) {
        Class::Refused { key, why } if key == name => Some(why.clone()),
        _ => None,
    }
}

#[test]
fn the_allowed_cases_that_never_rotate_take_their_rotation_settings_as_inert() {
    for case in ALLOWED_NON_ROTATING {
        let h = inputs()
            .join("star/test_suite")
            .join(case)
            .join("inlist_to_cc_header");
        let c = CaseConfig::read(&h, &inputs()).unwrap();
        let keys = c.report.refused_keys();
        for n in CASE_ROTATION_SETTINGS {
            assert!(inert(&c, n), "{case}: {n} is {:?}", class_of(&c, n));
            assert!(!keys.contains(*n), "{case}: {n} still refused");
        }
        assert!(!keys.contains(START_KEY), "{case}");
        // The reason names every condition it checked.
        let Class::InertByCase(why) = class_of(&c, "d_es_factor") else {
            unreachable!()
        };
        for word in [
            "change_rotation_flag",
            "change_initial_rotation_flag",
            "near-ZAMS",
            "torque hook",
            "extras",
            "start",
        ] {
            assert!(why.contains(word), "{case}: reason lacks {word}: {why}");
        }
        // The shipped start model of the part (copied to lgTmax.mod by
        // the case's `rn`) carries no rotation.
        let m = h.with_file_name("standard_lgTmax.mod");
        assert!(!model_rotates(&m).unwrap(), "{case}: {}", m.display());
    }
}

#[test]
fn the_oracle_mesa_and_the_frozen_engine_keep_rotation_off_in_those_cases() {
    let (Some(runs), Some(caps)) =
        (env_dir("SPYRES_MESA_RUNS"), env_dir("SPYRES_LAB_CAPTURES"))
    else {
        return;
    };
    for case in ALLOWED_NON_ROTATING {
        let dir = runs.join("star").join(case);
        let mut models = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "mod") {
                assert!(!model_rotates(&p).unwrap(), "MESA {}", p.display());
                models += 1;
            }
        }
        assert!(
            dir.join("final.mod").is_file() && models >= 2,
            "{case}: {models}"
        );
        let mut rows = 0;
        for e in std::fs::read_dir(caps.join("star").join(case)).unwrap() {
            let h = e.unwrap().path().join("trace/LOGS/history.data");
            if h.is_file() {
                rows += zero_rotation_rows(&h);
            }
        }
        assert!(rows > 0, "{case}: no frozen history rows");
    }
}

/// Rows of a history file, asserting `surf_avg_omega` and
/// `surf_avg_omega_crit` are 0 on each.
fn zero_rotation_rows(h: &Path) -> usize {
    let text = std::fs::read_to_string(h).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let names: Vec<&str> = lines[5].split_whitespace().collect();
    let cols: Vec<usize> = ["surf_avg_omega", "surf_avg_omega_crit"]
        .iter()
        .map(|c| names.iter().position(|n| n == c).expect(c))
        .collect();
    let mut n = 0;
    for r in &lines[6..] {
        let v: Vec<&str> = r.split_whitespace().collect();
        if v.len() != names.len() {
            continue;
        }
        for &i in &cols {
            let x: f64 = v[i].parse().unwrap();
            assert!(x == 0.0, "{}: {} = {x}", h.display(), names[i]);
        }
        n += 1;
    }
    n
}

/// A scratch case with `job` in `&star_job` and `controls` (which always
/// set `D_ES_factor = 1`) in `&controls`, plus `files`.
struct Scratch(PathBuf);

impl Scratch {
    fn new(
        tag: &str,
        job: &str,
        controls: &str,
        files: &[(&str, &str)],
    ) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_rotation_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("head"),
            format!(
                "&star_job\n{job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                 &controls\n  D_ES_factor = 1\n{controls}/\n"
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("src/run_star_extras.f90"),
            "subroutine extras_check_model(id)\nend subroutine\n",
        )
        .unwrap();
        for (f, t) in files {
            std::fs::write(dir.join(f), t).unwrap();
        }
        Self(dir)
    }
    fn read(&self) -> CaseConfig {
        CaseConfig::read(&self.0.join("head"), &inputs()).unwrap()
    }
    /// The case without its `D_ES_factor` line, so that nothing but what
    /// the test sets is a rotation setting.
    fn without_d_es(self) -> Self {
        let head = self.0.join("head");
        let text = std::fs::read_to_string(&head).unwrap();
        std::fs::write(&head, text.replace("  D_ES_factor = 1\n", "")).unwrap();
        self
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in ["head", "m.mod", "src/run_star_extras.f90"] {
            let _ = std::fs::remove_file(self.0.join(f));
        }
        let _ = std::fs::remove_dir(self.0.join("src"));
        let _ = std::fs::remove_dir(&self.0);
    }
}

/// Reads the case and asserts `D_ES_factor` and each of `named` are
/// refused by name, with `cause` in the reason of `D_ES_factor`.
fn assert_turns_on(
    tag: &str,
    job: &str,
    controls: &str,
    named: &[&str],
    cause: &str,
) {
    let s = Scratch::new(tag, job, controls, &[]);
    let c = s.read();
    let why = refused(&c, "d_es_factor").unwrap_or_else(|| {
        panic!("{tag}: d_es_factor is {:?}", class_of(&c, "d_es_factor"))
    });
    assert!(why.contains(cause), "{tag}: {why}");
    for n in named {
        assert!(
            refused(&c, n).is_some(),
            "{tag}: {n} is {:?}",
            class_of(&c, n)
        );
    }
}

/// Reads the case and asserts `D_ES_factor` and each of `named` are inert.
fn assert_stays_off(tag: &str, job: &str, named: &[&str]) {
    let s = Scratch::new(tag, job, "", &[]);
    let c = s.read();
    for n in ["d_es_factor"].iter().chain(named) {
        assert!(inert(&c, n), "{tag}: {n} is {:?}", class_of(&c, n));
    }
}

#[test]
fn nothing_set_but_a_rotation_factor_leaves_it_inert() {
    assert_stays_off("none", "", &[]);
}

/// Reads the case and asserts `D_ES_factor` and each of `named` are
/// honoured as rotation evolved, and the run's rotation settings are set.
fn assert_evolved(
    tag: &str,
    job: &str,
    controls: &str,
    named: &[&str],
) -> CaseConfig {
    let s = Scratch::new(tag, job, controls, &[]);
    let c = s.read();
    for n in ["d_es_factor"].iter().chain(named) {
        assert!(
            matches!(class_of(&c, n), Class::Honoured(w) if w.starts_with("rotation evolved")),
            "{tag}: {n} is {:?}",
            class_of(&c, n)
        );
    }
    let run = c.config.rotation_run.as_ref().expect("rotation_run set");
    assert!(c.config.rotation.is_some(), "{tag}");
    assert!(run.mix.d_es_factor == 1.0, "{tag}");
    c
}

#[test]
fn change_rotation_flag_with_new_rotation_flag_evolves_rotation() {
    let job = "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n";
    let c = assert_evolved(
        "change",
        job,
        "",
        &["change_rotation_flag", "new_rotation_flag"],
    );
    assert!(c.config.rotation_run.as_ref().unwrap().start.is_none());
    // Turning rotation off turns nothing on, and honours the off flags.
    let off = Scratch::new(
        "change_off",
        "  change_rotation_flag = .true.\n  new_rotation_flag = .false.\n",
        "",
        &[],
    )
    .read();
    assert!(
        inert(&off, "d_es_factor"),
        "change_off: d_es_factor is {:?}",
        class_of(&off, "d_es_factor")
    );
    assert!(off.config.rotation.is_none());
    assert!(off.config.rotation_run.is_none());
    for k in ["change_rotation_flag", "new_rotation_flag"] {
        assert!(
            matches!(
                class_of(&off, k),
                Class::Honoured(w) if w.contains("set_flags.f90:748-804")
            ),
            "change_off: {k} is {:?}",
            class_of(&off, k)
        );
    }
}

#[test]
fn change_initial_rotation_flag_with_new_rotation_flag_evolves_rotation() {
    let job = "  change_initial_rotation_flag = .true.\n  new_rotation_flag = .true.\n";
    assert_evolved(
        "change_initial",
        job,
        "",
        &["change_initial_rotation_flag", "new_rotation_flag"],
    );
    // new_rotation_flag alone changes nothing: MESA sets it itself in
    // each near-ZAMS branch.
    assert_stays_off(
        "new_alone",
        "  new_rotation_flag = .true.\n",
        &["new_rotation_flag"],
    );
}

#[test]
fn a_rotation_setting_the_engine_does_not_port_is_refused_by_name() {
    let job = "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n";
    let job_am = "  change_rotation_flag = .true.\n  \
                  new_rotation_flag = .true.\n  \
                  change_am_nu_rot_flag = .true.\n  \
                  new_am_nu_rot_flag = .true.\n";
    let s = Scratch::new(
        "unported",
        job_am,
        "  smooth_am_nu_rot = 1\n  surf_omega_div_omega_crit_limit = 0.9\n",
        &[],
    );
    let c = s.read();
    let why = refused(&c, "smooth_am_nu_rot").expect("refused");
    assert!(why.contains("the engine evolves rotation"), "{why}");
    assert!(matches!(
        class_of(&c, "surf_omega_div_omega_crit_limit"),
        Class::InertByCase(_)
    ));
    assert!(matches!(class_of(&c, "d_es_factor"), Class::Honoured(_)));

    let s_redo = Scratch::new(
        "omega_crit_redo",
        job,
        "  max_mdot_redo_cnt = 10\n  surf_omega_div_omega_crit_limit = 0.9\n",
        &[],
    );
    let c_redo = s_redo.read();
    assert!(matches!(
        class_of(&c_redo, "surf_omega_div_omega_crit_limit"),
        Class::Honoured(_)
    ));
    assert_eq!(
        c_redo.config.implicit_mdot.surf_omega_div_omega_crit_limit,
        0.9
    );

    let s_bad = Scratch::new(
        "omega_crit_redo_bad",
        job,
        "  max_mdot_redo_cnt = 10\n  surf_omega_div_omega_crit_limit = 0.0\n",
        &[],
    );
    let c_bad = s_bad.read();
    assert!(refused(&c_bad, "surf_omega_div_omega_crit_limit").is_some());
}

#[test]
fn the_conserve_angular_momentum_settings_fill_the_run_settings() {
    // inlist_conserve_J of conserve_angular_momentum, its rotation lines.
    let job =
        "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n  \
               set_initial_surface_rotation_v = .true.\n  \
               new_surface_rotation_v = 10\n  change_D_omega_flag = .true.\n  \
               new_D_omega_flag = .true.\n";
    let controls = "  am_nu_visc_factor = 0\n  \
                    am_D_mix_factor = 0.0333333333333333d0\n  D_DSI_factor = 0\n  \
                    D_SH_factor = 1\n  D_SSI_factor = 1\n  D_GSF_factor = 1\n  \
                    D_ST_factor = 1\n  clip_D_limit = 10\n  \
                    omega_function_weight = 20\n";
    let c = assert_evolved(
        "conserve",
        job,
        controls,
        &[
            "set_initial_surface_rotation_v",
            "new_surface_rotation_v",
            "change_d_omega_flag",
            "new_d_omega_flag",
            "am_nu_visc_factor",
            "am_d_mix_factor",
            "d_st_factor",
            "omega_function_weight",
        ],
    );
    let run = c.config.rotation_run.as_ref().unwrap();
    assert_eq!(
        run.start,
        Some(spyres_next_star::rotation_run::UniformOmega::SurfaceV(10.0))
    );
    let m = &run.mix;
    assert!(m.d_omega_flag);
    assert!(m.am_nu_visc_factor == 0.0);
    assert!(m.am_d_mix_factor == "0.0333333333333333".parse::<f64>().unwrap());
    assert!(m.d_dsi_factor == 0.0 && m.d_sh_factor == 1.0);
    assert!(m.d_st_factor == 1.0 && m.clip_d_limit == 10.0);
    assert!(run.premix_omega && run.omega_function_weight == 20.0);
    assert!(run.j_error_retry == 1e-6 && run.j_error_warn == 5e-6);
}

/// The rotational wind boost (`winds.f90:287-302, 412-476`): while
/// rotation evolves, its five controls are honoured at MESA's defaults and
/// when set, and fill the run's wind controls; the unported rotation
/// controls whose default turns nothing on are *at default* with their
/// reason, never *not looked at yet*.
#[test]
fn the_rotational_wind_boost_is_honoured_and_unported_defaults_are_judged() {
    let job = "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n";
    let c = assert_evolved(
        "boost_default",
        job,
        "",
        &[
            "mdot_omega_power",
            "max_rotational_mdot_boost",
            "max_mdot_jump_for_rotation",
            "rotational_mdot_kh_fac",
            "rotational_mdot_boost_fac",
        ],
    );
    let w = &c.config.winds;
    assert!(w.mdot_omega_power == 0.43 && w.max_rotational_mdot_boost == 1e4);
    assert!(w.max_mdot_jump_for_rotation == 2.0);
    assert!(w.rotational_mdot_kh_fac == 0.3);
    assert!(w.rotational_mdot_boost_fac == 1e5);
    for n in [
        "smooth_am_nu_rot",
        "use_accreted_material_j",
        "accreted_material_j",
    ] {
        assert!(
            matches!(class_of(&c, n), Class::AtDefault(_)),
            "{n} is {:?}",
            class_of(&c, n)
        );
    }
    for n in [
        "surf_omega_div_omega_crit_limit",
        "surf_omega_div_omega_crit_tol",
    ] {
        assert!(
            matches!(class_of(&c, n), Class::InertByCase(_)),
            "{n} is {:?}",
            class_of(&c, n)
        );
    }
    let set = assert_evolved(
        "boost_set",
        job,
        "  mdot_omega_power = 0.2\n  max_rotational_mdot_boost = 50\n  \
         max_mdot_jump_for_rotation = 1.5\n  rotational_mdot_kh_fac = 0.1\n  \
         rotational_mdot_boost_fac = 10\n",
        &["mdot_omega_power", "rotational_mdot_boost_fac"],
    );
    let w = &set.config.winds;
    assert!(w.mdot_omega_power == 0.2 && w.max_rotational_mdot_boost == 50.0);
    assert!(w.max_mdot_jump_for_rotation == 1.5);
    assert!(w.rotational_mdot_kh_fac == 0.1);
    assert!(w.rotational_mdot_boost_fac == 10.0);
}

/// One near-ZAMS trigger: refused with a nonzero target, inert with the
/// target zero.
fn near_zams(switch: &str, on: &str, target: &str) {
    let job = format!("  {switch} = {on}\n  {target} = 0.5\n");
    assert_turns_on(switch, &job, "", &[switch, target], switch);
    let off = format!("  {switch} = {on}\n  {target} = 0\n");
    assert_stays_off(&format!("{switch}_zero"), &off, &[switch]);
}

#[test]
fn near_zams_surface_rotation_v_steps_with_a_target_refuses() {
    near_zams(
        "set_near_zams_surface_rotation_v_steps",
        "10",
        "new_surface_rotation_v",
    );
}

#[test]
fn near_zams_omega_steps_with_a_target_refuses() {
    near_zams("set_near_zams_omega_steps", "10", "new_omega");
}

#[test]
fn near_zams_omega_div_omega_crit_steps_with_a_target_refuses() {
    near_zams(
        "set_near_zams_omega_div_omega_crit_steps",
        "10",
        "new_omega_div_omega_crit",
    );
}

/// One near-ZAMS relaxation: evolved, with the start's target, step
/// count and step cap read and rotation off until the limit; inert with
/// the target zero; refused beside a switch that turns rotation on from
/// the start, where MESA never reaches it (`run_star_support.f90:754`).
fn near_zams_relax(switch: &str, target: &str, want: OmegaTarget) {
    let job = format!(
        "  {switch} = .true.\n  {target} = 0.5\n  \
         num_steps_to_relax_rotation = 50\n  relax_omega_max_yrs_dt = 1d4\n"
    );
    let c = assert_evolved(
        switch,
        &job,
        "  lnuc_div_l_zams_limit = 0.95\n",
        &[
            switch,
            target,
            "num_steps_to_relax_rotation",
            "relax_omega_max_yrs_dt",
        ],
    );
    let run = c.config.rotation_run.as_ref().expect("rotation_run");
    let nz = run.near_zams.expect("near_zams");
    assert_eq!(nz.target, want, "{switch}");
    assert_eq!(nz.num_steps, 50, "{switch}");
    assert!(nz.max_yrs_dt == 1e4 && nz.lnuc_div_l_zams_limit == 0.95);
    assert!(run.start.is_none(), "{switch}");
    let off = format!("  {switch} = .true.\n  {target} = 0\n");
    assert_stays_off(&format!("{switch}_zero"), &off, &[switch]);
    let both = format!(
        "  {switch} = .true.\n  {target} = 0.5\n  \
         change_rotation_flag = .true.\n  new_rotation_flag = .true.\n"
    );
    assert_turns_on(&format!("{switch}_flag"), &both, "", &[switch], switch);
}

#[test]
fn near_zams_relax_omega_with_a_target_evolves_rotation_from_the_limit() {
    near_zams_relax(
        "near_zams_relax_omega",
        "new_omega",
        OmegaTarget::Omega(0.5),
    );
}

#[test]
fn near_zams_relax_omega_div_omega_crit_with_a_target_evolves_rotation() {
    near_zams_relax(
        "near_zams_relax_omega_div_omega_crit",
        "new_omega_div_omega_crit",
        OmegaTarget::OmegaDivOmegaCrit(0.5),
    );
}

#[test]
fn near_zams_relax_initial_surface_rotation_v_with_a_target_evolves() {
    near_zams_relax(
        "near_zams_relax_initial_surface_rotation_v",
        "new_surface_rotation_v",
        OmegaTarget::SurfaceV(0.5),
    );
}

/// After the near-ZAMS relax the cumulative energy error is set to
/// `new_cumulative_energy_error` (`relax.f90:4153-4154`); `.false.` for
/// `set_cumulative_energy_error_each_relax`, which would add the relax's
/// own steps, is refused by name.
#[test]
fn the_energy_error_after_the_near_zams_relax_is_set_and_false_is_refused() {
    let job = "  near_zams_relax_omega = .true.\n  new_omega = 0.5\n  \
               new_cumulative_energy_error = 3d40\n";
    let c =
        assert_evolved("each_relax", job, "", &["new_cumulative_energy_error"]);
    let nz = c.config.rotation_run.as_ref().and_then(|r| r.near_zams);
    assert_eq!(nz.expect("near_zams").cumulative_energy_error, Some(3e40));
    let off =
        format!("{job}  set_cumulative_energy_error_each_relax = .false.\n");
    let s = Scratch::new("each_relax_off", &off, "", &[]);
    let c = s.read();
    let why =
        refused(&c, "set_cumulative_energy_error_each_relax").expect("refused");
    assert!(why.contains("relax.f90:4153-4154"), "{why}");
}

/// The `smooth_*` widths of the rotational coefficients are read where
/// rotation evolves; `smooth_am_nu_rot` is inert without
/// `am_nu_rot_flag`.
#[test]
fn the_rotational_smoothing_widths_are_honoured() {
    let job = "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n";
    let c = assert_evolved(
        "smooth",
        job,
        "  smooth_d_st = 5\n  smooth_nu_st = 4\n  smooth_d_omega = 3\n  \
         smooth_d_sh = 2\n  smooth_am_nu_rot = 5\n",
        &[
            "smooth_d_st",
            "smooth_nu_st",
            "smooth_d_omega",
            "smooth_d_sh",
        ],
    );
    let sm = c.config.rotation_run.as_ref().expect("run").mix.smooth;
    assert_eq!((sm.d_st, sm.nu_st, sm.d_omega, sm.d_sh), (5, 4, 3, 2));
    assert_eq!((sm.d_dsi, sm.d_ssi, sm.d_es, sm.d_gsf), (0, 0, 0, 0));
    assert!(
        matches!(class_of(&c, "smooth_am_nu_rot"), Class::InertByCase(w) if w.contains("am_nu_rot_flag")),
        "{:?}",
        class_of(&c, "smooth_am_nu_rot")
    );
    // Also inert on a near-ZAMS rotation start when `am_nu_rot_flag` is off.
    let s_nz = Scratch::new(
        "smooth_nz",
        "  near_zams_relax_omega_div_omega_crit = .true.\n",
        "  smooth_am_nu_rot = 5\n",
        &[],
    );
    let c_nz = s_nz.read();
    assert!(
        matches!(class_of(&c_nz, "smooth_am_nu_rot"), Class::InertByCase(w) if w.contains("am_nu_rot_flag")),
        "{:?}",
        class_of(&c_nz, "smooth_am_nu_rot")
    );
    // And inert on a reloaded spinning start (`evolved(v) == false`,
    // `new_rotation_flag = .true.`, `change_rotation_flag = .false.`,
    // `near_zams_relax_omega_div_omega_crit = .false.`, `am_nu_rot_flag` off).
    let s_reload = Scratch::new(
        "smooth_reload",
        "  new_rotation_flag = .true.\n  change_rotation_flag = .false.\n  \
         near_zams_relax_omega_div_omega_crit = .false.\n",
        "  smooth_am_nu_rot = 5\n",
        &[],
    );
    let c_reload = s_reload.read();
    assert!(
        matches!(class_of(&c_reload, "smooth_am_nu_rot"), Class::InertByCase(w) if w.contains("am_nu_rot_flag")),
        "{:?}",
        class_of(&c_reload, "smooth_am_nu_rot")
    );
}

#[test]
fn use_other_torque_refuses() {
    assert_turns_on(
        "torque",
        "",
        "  use_other_torque = .true.\n",
        &[],
        "use_other_torque",
    );
}

#[test]
fn use_other_torque_implicit_refuses() {
    assert_turns_on(
        "torque_implicit",
        "",
        "  use_other_torque_implicit = .true.\n",
        &[],
        "use_other_torque_implicit",
    );
}

#[test]
fn extras_that_turn_rotation_on_refuse() {
    let extras = "subroutine x(id)\n  ! star_set_uniform_omega in a comment does not count\n  \
                  call star_set_rotation_flag(id, .true., ierr)\nend subroutine\n";
    let s =
        Scratch::new("extras", "", "", &[("src/run_star_extras.f90", extras)]);
    let c = s.read();
    let why = refused(&c, "d_es_factor").expect("refused");
    assert!(why.contains("set_rotation_flag"), "{why}");
    assert!(
        !why.contains("set_uniform_omega"),
        "a comment counted: {why}"
    );
}

/// A saved model of file type `kind`.
fn model(kind: u32) -> String {
    format!("! test\n!\n{kind:>14} -- model for mesa/star\n      model_number    1\n")
}

#[test]
fn a_start_model_that_carries_rotation_refuses_by_name_and_no_allowance_lifts_it(
) {
    let job = "  load_saved_model = .true.\n  load_model_filename = 'm.mod'\n";
    // File type 44: velocities and mlt_vc, no rotation (12M's lgTmax.mod).
    let s = Scratch::new("start_off", job, "", &[("m.mod", &model(44))]);
    let c = s.read();
    assert!(inert(&c, "d_es_factor"));
    assert!(!c.report.refused_keys().contains(START_KEY));
    // Bit 4 (omega) and bit 12 (j_rot), each alone.
    for (tag, kind) in [
        ("start_omega", 0x2C | (1 << 4)),
        ("start_jrot", 0x2C | (1 << 12)),
    ] {
        let s = Scratch::new(tag, job, "", &[("m.mod", &model(kind))]);
        let c = s.read();
        let keys = c.report.refused_keys();
        assert!(keys.contains(START_KEY), "{tag}: {keys:?}");
        let why = refused(&c, "d_es_factor").expect("refused by name");
        assert!(why.contains("m.mod"), "{tag}: {why}");
        // Allowing every refusal, the start one included, still stops.
        let allow: Vec<String> = keys.iter().cloned().collect();
        let e = c.clone().judge(&allow).unwrap_err().to_string();
        assert!(e.contains(START_KEY), "{tag}: {e}");
        let without: BTreeSet<_> =
            keys.iter().filter(|k| *k != START_KEY).collect();
        assert!(without.contains(&"d_es_factor".to_owned()), "{tag}");
    }
}

#[test]
fn a_start_model_with_omega_and_j_rot_evolves_rotation_with_the_case_settings()
{
    let job = "  load_saved_model = .true.\n  load_model_filename = 'm.mod'\n";
    let kind = 0x2C | (1 << 4) | (1 << 12);
    let s = Scratch::new(
        "start_both",
        job,
        "  D_SSI_factor = 1\n  \
                         surf_omega_div_omega_crit_limit = 0.9\n",
        &[("m.mod", &model(kind))],
    );
    let c = s.read();
    let keys = c.report.refused_keys();
    assert!(!keys.contains(START_KEY), "{keys:?}");
    assert!(
        matches!(class_of(&c, "d_es_factor"), Class::Honoured(w) if w.contains("m.mod"))
    );
    assert!(matches!(class_of(&c, "d_ssi_factor"), Class::Honoured(_)));
    // A rotation setting the engine does not port is refused by name.
    assert!(
        refused(&c, "surf_omega_div_omega_crit_limit").is_some(),
        "{keys:?}"
    );
    let run = c.config.rotation_run.as_ref().expect("rotation evolved");
    assert_eq!(run.mix.d_es_factor, 1.0);
    assert_eq!(run.mix.d_ssi_factor, 1.0);
    assert!(run.start.is_none());
    // A uniform omega on top of the start's j_rot keeps the refusal.
    let job2 = format!(
        "{job}  set_initial_surface_rotation_v = .true.\n  \
         new_surface_rotation_v = 10\n"
    );
    let c = Scratch::new("start_both_v", &job2, "", &[("m.mod", &model(kind))])
        .read();
    assert!(c.report.refused_keys().contains(START_KEY));
}

#[test]
fn change_rotation_flag_false_on_rotating_start_model_disables_rotation_and_honours_flags(
) {
    let job =
        "  load_saved_model = .true.\n  load_model_filename = 'm.mod'\n  \
               change_rotation_flag = .true.\n  new_rotation_flag = .false.\n";
    let kind = 0x2C | (1 << 4) | (1 << 12);
    let c = Scratch::new("start_both_off", job, "", &[("m.mod", &model(kind))])
        .read();
    assert!(!c.report.refused_keys().contains(START_KEY));
    assert!(c.config.rotation.is_none());
    assert!(c.config.rotation_run.is_none());
    assert_eq!(
        spyres_next_lab::intake::rotation::report_turns_rotation_off(&c.report),
        (true, true, false)
    );
    for k in ["change_rotation_flag", "new_rotation_flag"] {
        assert!(
            matches!(
                class_of(&c, k),
                Class::Honoured(w) if w.contains("set_flags.f90:748-804")
            ),
            "{k}: {:?}",
            class_of(&c, k)
        );
    }
}

#[test]
fn change_initial_rotation_flag_false_on_non_rotating_model_is_honoured() {
    let job = "  change_initial_rotation_flag = .true.\n  \
               new_rotation_flag = .false.\n";
    let c = Scratch::new("init_rot_off", job, "", &[]).read();
    assert!(c.config.rotation.is_none());
    assert!(c.config.rotation_run.is_none());
    assert_eq!(
        spyres_next_lab::intake::rotation::report_turns_rotation_off(&c.report),
        (true, false, true)
    );
    for k in ["change_initial_rotation_flag", "new_rotation_flag"] {
        assert!(
            matches!(
                class_of(&c, k),
                Class::Honoured(w) if w.contains("set_flags.f90:748-804")
            ),
            "{k}: {:?}",
            class_of(&c, k)
        );
    }
}

#[test]
fn the_dynamo_part_of_15m_dynamo_evolves_rotation_from_its_saved_model() {
    let h =
        inputs().join("star/test_suite/15M_dynamo/inlist_15M_dynamo_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    // Only the case's extras file and its control, whose hooks the case
    // runner attaches, are refused here.
    let keys = c.report.refused_keys();
    assert!(
        keys.iter()
            .all(|k| k == "run_star_extras" || k == "x_logical_ctrl"),
        "{keys:?}"
    );
    let run = c.config.rotation_run.as_ref().expect("rotation evolved");
    assert_eq!(run.mix.am_nu_st_factor, 10.0);
    assert_eq!(run.mix.d_st_factor, 1.0);
    // The saved model carries no D_omega bit and the part does not set it
    // (read_model.f90:349, 658-659).
    assert!(!run.mix.d_omega_flag);
}

#[test]
fn extras_that_cannot_be_read_refuse() {
    let s = Scratch::new("no_extras", "", "", &[]);
    std::fs::remove_file(s.0.join("src/run_star_extras.f90")).unwrap();
    let c = s.read();
    let why = refused(&c, "d_es_factor").expect("refused");
    assert!(why.contains("cannot be checked"), "{why}");
}

/// The `&star_job` lines that turn rotation on with omega = 0 everywhere,
/// as `check_redo`'s inlist does (`inlist_check_redo:29-32`).
const ZERO_ON: &str =
    "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n  \
                       set_initial_omega = .true.\n  new_omega = 0\n";

fn zero(c: &CaseConfig, name: &str) -> bool {
    matches!(class_of(c, name), Class::InertByCase(w) if w.starts_with(ZERO_PREFIX))
}

#[test]
fn rotation_turned_on_with_omega_zero_everywhere_is_inert() {
    let c = Scratch::new("zero", ZERO_ON, "", &[]).without_d_es().read();
    for n in [
        "change_rotation_flag",
        "new_rotation_flag",
        "set_initial_omega",
    ] {
        assert!(zero(&c, n), "{n} is {:?}", class_of(&c, n));
    }
    assert!(c.config.rotation_run.is_none());
    // Any other rotation setting makes it rotation evolved.
    let c = Scratch::new("zero_des", ZERO_ON, "", &[]).read();
    assert!(matches!(class_of(&c, "d_es_factor"), Class::Honoured(_)));
    assert!(c.config.rotation_run.is_some());
}

#[test]
fn a_nonzero_omega_target_sets_the_start_rotation() {
    let job = ZERO_ON.replace("new_omega = 0", "new_omega = 1d-5");
    let c = Scratch::new("omega_target", &job, "", &[])
        .without_d_es()
        .read();
    assert!(matches!(
        class_of(&c, "set_initial_omega"),
        Class::Honoured(_)
    ));
    assert_eq!(
        c.config.rotation_run.as_ref().unwrap().start,
        Some(spyres_next_star::rotation_run::UniformOmega::Omega(1e-5))
    );
}

#[test]
fn set_initial_omega_div_omega_crit_honours_keys_and_sets_start() {
    let job =
        "  change_rotation_flag = .true.\n  new_rotation_flag = .true.\n  \
               set_initial_omega_div_omega_crit = .true.\n  \
               new_omega_div_omega_crit = 0.2d0\n";
    let c = assert_evolved(
        "omega_crit_start",
        job,
        "",
        &[
            "change_rotation_flag",
            "new_rotation_flag",
            "set_initial_omega_div_omega_crit",
            "new_omega_div_omega_crit",
        ],
    );
    assert_eq!(
        c.config.rotation_run.as_ref().unwrap().start,
        Some(
            spyres_next_star::rotation_run::UniformOmega::OmegaDivOmegaCrit(
                0.2
            )
        )
    );
}

#[test]
fn a_relax_omega_switch_is_refused_by_its_name() {
    let job = format!("{ZERO_ON}  relax_omega = .true.\n");
    let c = Scratch::new("relax", &job, "", &[]).without_d_es().read();
    let why = refused(&c, "relax_omega").expect("refused");
    assert!(why.contains("relaxes omega"), "{why}");
    assert!(!zero(&c, "change_rotation_flag"));
}

#[test]
fn accreted_angular_momentum_is_honoured_and_keeps_rotation_active() {
    let c = Scratch::new(
        "accreted_j",
        ZERO_ON,
        "  use_accreted_material_j = .true.\n  accreted_material_j = 1d17\n",
        &[],
    )
    .without_d_es()
    .read();
    assert!(refused(&c, "use_accreted_material_j").is_none());
    assert!(refused(&c, "accreted_material_j").is_none());
    assert!(!zero(&c, "change_rotation_flag"));
}

#[test]
fn a_torque_hook_keeps_rotation_with_omega_zero_refused() {
    let c = Scratch::new(
        "zero_torque",
        ZERO_ON,
        "  use_other_torque = .true.\n",
        &[],
    )
    .without_d_es()
    .read();
    let why = refused(&c, "change_rotation_flag").expect("refused");
    assert!(why.contains("use_other_torque"), "{why}");
    assert!(refused(&c, "use_other_torque").is_some());
}

#[test]
fn a_rotating_start_refuses_rotation_with_omega_zero() {
    let job = format!(
        "{ZERO_ON}  load_saved_model = .true.\n  load_model_filename = 'm.mod'\n"
    );
    let c = Scratch::new(
        "zero_start",
        &job,
        "",
        &[("m.mod", &model(0x2C | (1 << 4)))],
    )
    .without_d_es()
    .read();
    assert!(c.report.refused_keys().contains(START_KEY));
    let why = refused(&c, "change_rotation_flag").expect("refused");
    assert!(why.contains("m.mod"), "{why}");
}

#[test]
fn relax_initial_omega_div_omega_crit_is_honoured_and_validates_inputs() {
    let job = "  change_initial_rotation_flag = .true.\n\
               \x20 new_rotation_flag = .true.\n\
               \x20 relax_initial_omega_div_omega_crit = .true.\n\
               \x20 new_omega_div_omega_crit = 0.9d0\n\
               \x20 num_steps_to_relax_rotation = 100\n\
               \x20 relax_omega_max_yrs_dt = 1d9\n";
    let c = assert_evolved(
        "relax_init_w_crit",
        job,
        "",
        &[
            "relax_initial_omega_div_omega_crit",
            "new_omega_div_omega_crit",
            "num_steps_to_relax_rotation",
            "relax_omega_max_yrs_dt",
        ],
    );
    let rs = c
        .config
        .rotation_run
        .as_ref()
        .and_then(|r| r.relax_start)
        .expect("relax_start populated");
    assert_eq!(rs.target, OmegaTarget::OmegaDivOmegaCrit(0.9));
    assert_eq!(rs.num_steps, 100);
    assert_eq!(rs.max_yrs_dt, 1.0e9);

    let bad_steps = Scratch::new(
        "relax_init_w_crit_bad_steps",
        "  change_initial_rotation_flag = .true.\n\
         \x20 new_rotation_flag = .true.\n\
         \x20 relax_initial_omega_div_omega_crit = .true.\n\
         \x20 new_omega_div_omega_crit = 0.9d0\n\
         \x20 num_steps_to_relax_rotation = 0\n\
         \x20 relax_omega_max_yrs_dt = 1d9\n",
        "",
        &[],
    )
    .read();
    assert!(refused(&bad_steps, "num_steps_to_relax_rotation").is_some());

    let bad_dt = Scratch::new(
        "relax_init_w_crit_bad_dt",
        "  change_initial_rotation_flag = .true.\n\
         \x20 new_rotation_flag = .true.\n\
         \x20 relax_initial_omega_div_omega_crit = .true.\n\
         \x20 new_omega_div_omega_crit = 0.9d0\n\
         \x20 num_steps_to_relax_rotation = 100\n\
         \x20 relax_omega_max_yrs_dt = -1d0\n",
        "",
        &[],
    )
    .read();
    assert!(refused(&bad_dt, "relax_omega_max_yrs_dt").is_some());
}

#[test]
fn w_div_wc_flag_is_honoured_and_refuses_j_rot_flag() {
    let ok = Scratch::new(
        "w_div_wc_ok",
        "  change_initial_rotation_flag = .true.\n\
         \x20 new_rotation_flag = .true.\n\
         \x20 set_initial_omega_div_omega_crit = .true.\n\
         \x20 new_omega_div_omega_crit = 0.5d0\n\
         \x20 change_initial_w_div_wc_flag = .true.\n\
         \x20 new_w_div_wc_flag = .true.\n",
        "",
        &[],
    )
    .read();
    let (sr, _) = ok.config.rotation.expect("rotation");
    assert!(sr.controls.w_div_wc_flag);
    assert!(refused(&ok, "change_initial_w_div_wc_flag").is_none());
    assert!(refused(&ok, "new_w_div_wc_flag").is_none());

    let bad = Scratch::new(
        "w_div_wc_with_j_rot",
        "  change_initial_rotation_flag = .true.\n\
         \x20 new_rotation_flag = .true.\n\
         \x20 change_initial_w_div_wc_flag = .true.\n\
         \x20 new_w_div_wc_flag = .true.\n\
         \x20 change_initial_j_rot_flag = .true.\n\
         \x20 new_j_rot_flag = .true.\n",
        "",
        &[],
    )
    .read();
    assert!(refused(&bad, "change_initial_w_div_wc_flag").is_some());
    assert!(refused(&bad, "change_initial_j_rot_flag").is_some());
}
