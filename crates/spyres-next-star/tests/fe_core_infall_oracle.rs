// SPDX-License-Identifier: GPL-3.0-or-later
//! `Report::fe_core_infall` and `Report::fe_core_mass` (`#2225`, the 12M
//! keys, patch D) against the frozen engine's `compute_core_masses` and
//! `eval_core_infall_and_rebound_cms` (`star/private/report.f90:376-420`,
//! `1093-1122`), bit for bit, and against the value MESA printed when it
//! stopped 12M and 20M.
//!
//! MESA forms `fe_core_infall` in `do_report` at the end of each step,
//! after the solve (`evolve.f90:715-721`), from the face velocities `v` of
//! the accepted state, and `do_check_limits` then tests it
//! (`do_one_utils.f90:1101`). The states used here:
//!
//! - MESA's own `final.mod` of the 12M and 20M reference runs: the
//!   accepted state on which MESA stopped with `fe_core_infall >
//!   fe_core_infall_limit`. MESA printed the value in km/s with 19 digits
//!   (`trace_history_value_name`, `history.f90:2131`), enough to fix every
//!   bit.
//! - The shipped start models of their last part (`standard_lgTmax.mod`).
//! - The captured states of `20M_pre_ms_to_core_collapse/p1_states`. Their
//!   manifest says `start_state = "solver state at the call: after
//!   remeshing and any operator-split burn of the step, before the first
//!   Newton correction"`: not a state MESA reports on, so only the two
//!   engines are compared there, as functions of the same state.
//! - Made-up states reaching each branch.
//!
//! Where the frozen engine is given a state of the new engine, its `q`,
//! `dq` and `m` are formed as the report forms them (`q` the mass inside
//! the face over `xmstar`, `m = M_center + q xmstar`), and both values
//! must agree bit for bit. On the `.mod` states the frozen engine keeps
//! MESA's own `q`: the infall must still agree bit for bit, the iron
//! core's mass is printed ([`same_infall`]).

use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::init_mod::{load_mod_file, StartOverrides};
use spyres_next_star::physics::face_masses;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::species::Species;
use spyres_star::evolve::core_masses::eval_core_infall_and_rebound_cms;
use spyres_star::io::model_io::do_read_saved_model;
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::{StarControls, StarJobControls, StarModel};

const NET: &str = "approx21_cr60_plus_co56.net";
const ZBASE: f64 = 0.0142;

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn env_dir(var: &str, sub: &str, what: &str) -> Option<PathBuf> {
    let d = std::env::var_os(var)
        .map(|d| PathBuf::from(d).join(sub))
        .filter(|p| p.is_dir());
    if d.is_none() {
        assert!(
            !require_zero_skips(),
            "{var} unset: set it to {what}, or SPYRES_REQUIRE_ZERO_SKIPS=0 \
             to skip"
        );
        eprintln!("SKIPPED: {var} unset");
    }
    d
}

/// The new engine's `(fe_core_mass, fe_core_infall)` of `s`.
fn ours(s: &State, sp: &Species, ctl: ReportControls) -> (f64, f64) {
    let r = Report::new(s, sp, &[], ctl);
    (
        r.fe_core_mass().expect("fe_core_mass"),
        r.fe_core_infall().expect("fe_core_infall"),
    )
}

/// The frozen engine's `(fe_core_mass, fe_core_infall)` of `fm`.
fn frozen(fm: &StarModel) -> (f64, f64) {
    let cores = compute_core_masses(fm);
    let (infall, _, _) = eval_core_infall_and_rebound_cms(fm, &cores);
    (cores.fe_core_mass, infall)
}

/// A frozen model holding `s`, with `q`, `dq` and `m` as the report forms
/// them and the controls `ctl`.
fn frozen_of(s: &State, sp: &Species, ctl: ReportControls) -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut sc = StarControls::default();
    sc.v_flag = s.vel.is_some();
    sc.ts_stop.fe_core_infall_mass = ctl.fe_core_infall_mass;
    sc.output.report_max_infall_inside_fe_core =
        ctl.report_max_infall_inside_fe_core;
    let nz = s.n_zones();
    let mut fm = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    let face = face_masses(&s.dm);
    let xmstar = face[0];
    fm.m_center = s.inner.m;
    fm.xmstar = xmstar;
    fm.mstar = s.inner.m + xmstar;
    fm.q = face.iter().map(|f| f / xmstar).collect();
    fm.dq = s.dm.iter().map(|d| d / xmstar).collect();
    fm.m = fm.q.iter().map(|q| s.inner.m + q * xmstar).collect();
    fm.dm.clone_from(&s.dm);
    fm.lnd.clone_from(&s.ln_rho);
    fm.ln_t.clone_from(&s.ln_t);
    fm.ln_r.clone_from(&s.ln_r);
    fm.r = s.ln_r.iter().map(|l| spyres_math::exp(*l)).collect();
    fm.lum.clone_from(&s.lum);
    if let Some(v) = &s.vel {
        fm.v.clone_from(v);
    }
    for k in 0..nz {
        for j in 0..sp.n() {
            fm.xa[k * sp.n() + j] = s.x.get(j, k);
        }
    }
    fm
}

/// The infall bit for bit; the iron core's mass printed, not judged.
///
/// The report forms `q` from the cells' masses (`q = m_face / xmstar`),
/// where MESA, and the frozen engine after it, carry `q` itself (read
/// from a `.mod`'s `dq`, then moved by remeshing). The two differ in the
/// last bits, and so does the core mass interpolated in `q`
/// (`set_core_info`, `report.f90:1229-1259`), by about `1e-14` relative on
/// the `.mod` states. It enters the infall only through which cells lie
/// inside the core.
fn same_infall(label: &str, a: (f64, f64), b: (f64, f64)) {
    assert_eq!(
        a.1.to_bits(),
        b.1.to_bits(),
        "{label}: infall ours {:e}, frozen {:e}",
        a.1,
        b.1
    );
    eprintln!(
        "{label}: fe_core_mass ours {:.17e} frozen {:.17e} rel {:.2e}",
        a.0,
        b.0,
        (a.0 - b.0).abs() / b.0.abs().max(f64::MIN_POSITIVE)
    );
}

fn same(label: &str, a: (f64, f64), b: (f64, f64)) {
    assert_eq!(
        (a.0.to_bits(), a.1.to_bits()),
        (b.0.to_bits(), b.1.to_bits()),
        "{label}: ours (fe_core_mass {:e}, infall {:e}), frozen ({:e}, {:e})",
        a.0,
        a.1,
        b.0,
        b.1
    );
}

/// The `fe_core_infall` (km/s) MESA printed on stopping, from `out.txt`:
/// its last trace line, after the stop.
fn printed_infall_kms(out: &Path) -> f64 {
    let text = std::fs::read_to_string(out).expect("out.txt");
    let line = text
        .lines()
        .rfind(|l| l.trim_start().starts_with("fe_core_infall "))
        .expect("fe_core_infall line");
    line.split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .expect("value")
}

/// Loads `path` in both engines.
fn both(path: &Path, dir: Option<&Path>) -> (State, StarModel) {
    let sp = Species::of_net_name(NET).expect("species");
    let text = std::fs::read_to_string(path).expect("read .mod");
    let loaded =
        load_mod_file(path, &sp, &StartOverrides::default()).expect("new");
    let mut sc = StarControls::default();
    sc.zbase = ZBASE;
    let mut job = StarJobControls::default();
    NET.clone_into(&mut job.net_name);
    let fm = do_read_saved_model(&text, sc, job, dir).expect("frozen");
    (loaded.state, fm)
}

#[test]
fn mesas_stopping_state_of_12m_and_20m_gives_the_infall_mesa_printed() {
    let Some(runs) = env_dir(
        "SPYRES_MESA_RUNS",
        "star",
        "the MESA 26.4.1 reference runs (mesa-histories-v4 runs/)",
    ) else {
        return;
    };
    let sp = Species::of_net_name(NET).expect("species");
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let dir = runs.join(case);
        let (s, fm) = both(&dir.join("final.mod"), Some(&dir));
        assert!(fm.controls.v_flag, "{case}: v_flag");
        let got = ours(&s, &sp, ReportControls::default());
        same_infall(case, got, frozen(&fm));
        let want = printed_infall_kms(&dir.join("out.txt"));
        eprintln!(
            "{case}: fe_core_mass {} Msun, fe_core_infall {} km/s, MESA \
             printed {want}",
            got.0,
            got.1 * 1e-5
        );
        assert_eq!((got.1 * 1e-5).to_bits(), want.to_bits(), "{case}");
        // `fe_core_infall_limit = 1d7` in their last part.
        assert!(got.1 > 1e7, "{case}");
    }
}

#[test]
fn the_start_models_of_the_last_part_match_the_frozen_engine() {
    let Some(suite) = env_dir(
        "MESA_DIR",
        "star/test_suite",
        "the MESA test inputs (star/test_suite)",
    ) else {
        return;
    };
    let sp = Species::of_net_name(NET).expect("species");
    for case in ["12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"] {
        let dir = suite.join(case);
        let (s, fm) = both(&dir.join("standard_lgTmax.mod"), Some(&dir));
        let got = ours(&s, &sp, ReportControls::default());
        eprintln!("{case} lgTmax: fe_core_mass {}, infall {}", got.0, got.1);
        same_infall(case, got, frozen(&fm));
        // With the report's `q`, the frozen engine gives the same bits.
        same(
            &format!("{case} formed"),
            got,
            frozen(&frozen_of(&s, &sp, ReportControls::default())),
        );
    }
}

#[test]
fn the_captured_20m_states_match_the_frozen_engine() {
    let Some(dir) = env_dir(
        "SPYRES_LAB_CAPTURES",
        "star/20M_pre_ms_to_core_collapse/p1_states",
        "the lab captures",
    ) else {
        return;
    };
    let sp = Species::of_net_name(NET).expect("species");
    let cap = spyres_next_capture::Capture::open(&dir).expect("capture");
    assert!(cap.manifest.snapshots.len() >= 12);
    for e in &cap.manifest.snapshots {
        let snap = cap.snapshot(e.star, e.model, e.call).expect("snapshot");
        // The age is not read here.
        let s = snap.state_with_age(0.0).expect("state");
        assert!(s.vel.is_some());
        for ctl in [
            ReportControls::default(),
            ReportControls {
                report_max_infall_inside_fe_core: false,
                fe_core_infall_mass: 0.0,
                ..ReportControls::default()
            },
        ] {
            let got = ours(&s, &sp, ctl);
            same(
                &format!("model {} call {}", e.model, e.call),
                got,
                frozen(&frozen_of(&s, &sp, ctl)),
            );
        }
    }
}

/// A made-up star of `nz` cells, centre last: iron (`fe56`) below
/// `fe_cells` from the centre, silicon above, face velocities `v`.
fn made_up(nz: usize, fe_cells: usize, v: Option<Vec<f64>>) -> State {
    let sp = Species::of_net_name(NET).expect("species");
    let (fe, si) = (
        sp.index("fe56").expect("fe56"),
        sp.index("si28").expect("si28"),
    );
    let mut x = SpeciesMajor::zeros(sp.n(), nz);
    for k in 0..nz {
        let j = if k >= nz - fe_cells { fe } else { si };
        x.set(j, k, 1.0);
    }
    let dm: Vec<f64> = (0..nz)
        .map(|k| 0.05 * M_SUN * (1.0 + 0.01 * k as f64))
        .collect();
    State {
        dm,
        ln_rho: vec![10.0; nz],
        ln_t: vec![22.0; nz],
        ln_r: (0..nz).map(|k| 22.0 - 0.1 * k as f64).collect(),
        lum: vec![1e38; nz],
        vel: v,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: 1.0,
        model_number: 1,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    }
}

#[test]
fn every_branch_of_the_infall_matches_the_frozen_engine_on_made_up_states() {
    let sp = Species::of_net_name(NET).expect("species");
    let nz = 40;
    let infall = |fast_at: usize, speed: f64| {
        let mut v: Vec<f64> = (0..nz).map(|k| -1e5 * k as f64).collect();
        v[fast_at] = -speed;
        v
    };
    let quiet = ReportControls::default();
    let anywhere = ReportControls {
        report_max_infall_inside_fe_core: false,
        ..quiet
    };
    let points: Vec<(&str, State, ReportControls, bool)> = vec![
        ("no velocities", made_up(nz, 10, None), quiet, false),
        (
            "no iron core",
            made_up(nz, 0, Some(infall(35, 2e7))),
            quiet,
            false,
        ),
        (
            "fastest inside the core",
            made_up(nz, 10, Some(infall(35, 2e7))),
            quiet,
            true,
        ),
        (
            "fastest outside the core, inside asked",
            made_up(nz, 10, Some(infall(5, 2e7))),
            quiet,
            true,
        ),
        (
            "fastest outside the core, anywhere asked",
            made_up(nz, 10, Some(infall(5, 2e7))),
            anywhere,
            true,
        ),
        (
            "too little mass falling in",
            made_up(nz, 1, Some(infall(39, 2e7))),
            quiet,
            false,
        ),
        (
            "the boundary cell is in the range",
            made_up(nz, 10, Some(infall(29, 2e7))),
            quiet,
            true,
        ),
        (
            "every cell iron",
            made_up(nz, nz, Some(infall(0, 2e7))),
            quiet,
            true,
        ),
        (
            "everything moving outwards",
            made_up(nz, 10, Some(vec![1e5; nz])),
            quiet,
            false,
        ),
    ];
    for (label, s, ctl, on) in points {
        let got = ours(&s, &sp, ctl);
        let want = frozen(&frozen_of(&s, &sp, ctl));
        eprintln!("{label}: fe_core_mass {} infall {:e}", got.0, got.1);
        same(label, got, want);
        assert_eq!(got.1 > 0.0, on, "{label}");
    }
}
