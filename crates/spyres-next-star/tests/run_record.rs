// SPDX-License-Identifier: GPL-3.0-or-later
//! The run record (review A3, `#2225`): every setting of a run is written
//! with its name, and the list of what a run leaves out follows its
//! settings (`star_run`'s refusals are tested in `spyres-next-lab`).

use spyres_next_star::StarConfig;

#[test]
fn every_setting_has_one_line_and_a_changed_setting_changes_its_line() {
    let base = StarConfig::new("basic.net", 0.02, 1.89);
    let names: Vec<&str> = base.settings().iter().map(|(k, _)| *k).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "duplicate names: {names:?}");
    let changed = |f: &dyn Fn(&mut StarConfig)| -> Vec<&'static str> {
        let mut c = base.clone();
        f(&mut c);
        base.settings()
            .into_iter()
            .zip(c.settings())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    };
    assert_eq!(changed(&|c| c.reimers_eta = 0.5), ["reimers_eta"]);
    assert_eq!(changed(&|c| c.remesh = true), ["remesh"]);
    assert_eq!(changed(&|c| c.zbase = 0.04), ["zbase"]);
    assert_eq!(changed(&|c| c.conv.alpha = 2.0), ["mixing_length_alpha"]);
    assert_eq!(changed(&|c| c.mesa_limits = true), ["mesa_limits"]);
    assert_eq!(
        changed(&|c| c.mesh_boundary_dq = 1e-4),
        ["mesh_boundary_dq"]
    );
    assert_eq!(
        changed(&|c| c.log_l_upper_limit = 0.7),
        ["log_l_upper_limit"]
    );
    assert_eq!(changed(&|c| c.schedule = vec![1.0, 2.0]), ["schedule"]);
}

#[test]
fn the_missing_list_says_whether_this_run_has_winds_and_remeshing() {
    let mut c = StarConfig::new("basic.net", 0.02, 1.89);
    let has = |c: &StarConfig, s: &str| {
        spyres_next_star::missing(c).iter().any(|m| m.contains(s))
    };
    assert!(has(&c, "winds: none in this run"));
    assert!(has(&c, "no remeshing in this run"));
    assert!(!has(&c, "remap: "));
    assert!(has(&c, "lab controller"));
    c.reimers_eta = 0.5;
    c.remesh = true;
    c.mesa_limits = true;
    assert!(has(&c, "RGB Reimers (eta 0.5)"));
    assert!(has(&c, "AGB Reimers (eta 0.5,"));
    assert!(!has(&c, "no remeshing in this run"));
    // The mesh plan and remap steps no control names, one line each.
    for r in spyres_next_star::REMESH_MISSING {
        assert!(has(&c, r), "{r}");
    }
    assert!(has(&c, "MESA's timestep limits as transcribed"));
    assert!(has(&c, "Teff_lower_limit"));
    // Every MESA limit left out by decision is in the list, and only those.
    let not_applied = c
        .mesa_controls
        .entries()
        .iter()
        .filter(|e| {
            matches!(
                e.class,
                spyres_next_star::mesa_limits::LimitClass::NotApplied(_)
            )
        })
        .count();
    let listed = spyres_next_star::missing(&c)
        .iter()
        .filter(|m| m.contains("MESA limit not applied"))
        .count();
    assert_eq!(listed, not_applied);
    c.mesa_limits = false;
    assert!(!has(&c, "MESA limit not applied"));
}
