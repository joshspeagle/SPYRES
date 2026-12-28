// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated config-reach change test (`#2432` item 2) for `spyres-next-astero`.
//!
//! Kept in `spyres-next-astero/tests/` because `spyres-next-astero` depends
//! on `spyres-next-lab` (avoids a Cargo circular dependency). Tests the exact
//! config path [`prepare_astero_trial_config`] handed to each trial star and
//! asserts that every known clobber on this base commit stays listed in
//! [`is_known_drop`] until fixed. Zero `#[ignore]`, zero engine runs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_astero::inlist::controls::{AsteroParamSet, AsteroSearchControls};
use spyres_next_astero::driver::prepare_astero_trial_config;
use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_star::StarConfig;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn mesa_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

#[derive(Debug, Clone, Copy)]
enum BaseKind {
    Mixing,
    MixingOvershoot,
    Diffusion,
    Burning,
    BurningNoSplit,
}

#[derive(Debug, Clone, Copy)]
struct Case {
    group: &'static str,
    inlist_key: &'static str,
    name: &'static str,
    base: BaseKind,
    base_val: Option<&'static str>,
    value: &'static str,
    extend_net: bool,
}

/// Exact controls clobbered by `apply_param_set_to_config` or unwired in
/// `spyres-next-astero` on `63651d250`.
fn is_known_drop(name: &str) -> bool {
    matches!(
        name,
        "mixing_length_alpha"
            | "overshoot_scheme"
            | "overshoot_zone_type"
            | "overshoot_zone_loc"
            | "overshoot_bdy_loc"
            | "overshoot_f"
            | "overshoot_f0"
            | "overshoot_d0"
            | "overshoot_delta0"
            | "auto_extend_net"
    )
}

fn base_entries(
    kind: BaseKind,
) -> (
    &'static [(&'static str, &'static str)],
    &'static [(&'static str, &'static str)],
) {
    match kind {
        BaseKind::Mixing => (
            &[],
            &[
                ("mlt_option", "'Henyey'"),
                ("mixing_length_alpha", "1.8d0"),
                ("use_ledoux_criterion", ".true."),
                ("alpha_semiconvection", "0.01d0"),
                ("thermohaline_coeff", "1.0d0"),
            ],
        ),
        BaseKind::MixingOvershoot => (
            &[],
            &[
                ("overshoot_scheme(1)", "'exponential'"),
                ("overshoot_zone_type(1)", "'burn_H'"),
                ("overshoot_zone_loc(1)", "'core'"),
                ("overshoot_bdy_loc(1)", "'top'"),
                ("overshoot_f(1)", "0.014d0"),
                ("overshoot_f0(1)", "0.004d0"),
            ],
        ),
        BaseKind::Diffusion => (
            &[],
            &[
                ("do_element_diffusion", ".true."),
                ("do_diffusion_heating", ".true."),
                ("diffusion_use_full_net", ".false."),
            ],
        ),
        BaseKind::Burning => (
            &[
                ("change_net", ".true."),
                ("new_net_name", "'basic.net'"),
                ("auto_extend_net", ".true."),
            ],
            &[("op_split_burn", ".true.")],
        ),
        BaseKind::BurningNoSplit => (
            &[
                ("change_net", ".true."),
                ("new_net_name", "'basic.net'"),
                ("auto_extend_net", ".true."),
            ],
            &[("op_split_burn", ".false.")],
        ),
    }
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            group: "controls",
            inlist_key: "mixing_length_alpha",
            name: "mixing_length_alpha",
            base: BaseKind::Mixing,
            base_val: None,
            value: "2.1d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "mlt_option",
            name: "mlt_option",
            base: BaseKind::Mixing,
            base_val: None,
            value: "'ML1'",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "alpha_semiconvection",
            name: "alpha_semiconvection",
            base: BaseKind::Mixing,
            base_val: None,
            value: "0.1d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "thermohaline_coeff",
            name: "thermohaline_coeff",
            base: BaseKind::Mixing,
            base_val: None,
            value: "2.5d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_scheme(1)",
            name: "overshoot_scheme",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "'step'",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_zone_type(1)",
            name: "overshoot_zone_type",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "'burn_He'",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_zone_loc(1)",
            name: "overshoot_zone_loc",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "'shell'",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_bdy_loc(1)",
            name: "overshoot_bdy_loc",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "'bottom'",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_f(1)",
            name: "overshoot_f",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "0.025d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_f0(1)",
            name: "overshoot_f0",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "0.006d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_d0(1)",
            name: "overshoot_d0",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "1.0d5",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_delta0(1)",
            name: "overshoot_delta0",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "2.0d0",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "overshoot_d_min",
            name: "overshoot_d_min",
            base: BaseKind::MixingOvershoot,
            base_val: None,
            value: "1.0d2",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "do_element_diffusion",
            name: "do_element_diffusion",
            base: BaseKind::Diffusion,
            base_val: None,
            value: ".false.",
            extend_net: false,
        },
        Case {
            group: "controls",
            inlist_key: "diffusion_class_factor(1)",
            name: "diffusion_class_factor",
            base: BaseKind::Diffusion,
            base_val: Some("1.0d0"),
            value: "2.0d0",
            extend_net: false,
        },
        Case {
            group: "star_job",
            inlist_key: "auto_extend_net",
            name: "auto_extend_net",
            base: BaseKind::Burning,
            base_val: None,
            value: ".false.",
            extend_net: true,
        },
        Case {
            group: "controls",
            inlist_key: "op_split_burn",
            name: "op_split_burn",
            base: BaseKind::BurningNoSplit,
            base_val: None,
            value: ".true.",
            extend_net: false,
        },
    ]
}

fn write_inlist(
    star_job: &[(&str, &str)],
    controls: &[(&str, &str)],
    extra: Option<(&str, &str, &str)>,
) -> (PathBuf, PathBuf) {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join(format!("spyres_astero_change_{}_{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join("inlist");
    let mut sj: Vec<(&str, &str)> = star_job.to_vec();
    let mut ct: Vec<(&str, &str)> = controls.to_vec();
    if let Some((g, k, v)) = extra {
        let target = if g == "star_job" { &mut sj } else { &mut ct };
        if let Some(slot) =
            target.iter_mut().find(|(ek, _)| ek.eq_ignore_ascii_case(k))
        {
            *slot = (k, v);
        } else {
            target.push((k, v));
        }
    }
    let mut buf = String::from("&star_job\n");
    for (k, v) in sj {
        buf.push_str(&format!("  {k} = {v}\n"));
    }
    buf.push_str("/\n&controls\n");
    for (k, v) in ct {
        buf.push_str(&format!("  {k} = {v}\n"));
    }
    buf.push_str("/\n");
    std::fs::write(&path, buf).expect("write temp inlist");
    (dir, path)
}

fn remove_inlist(dir: PathBuf, path: PathBuf) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_dir(dir);
}

fn settings_diff(base: &StarConfig, pert: &StarConfig) -> Vec<&'static str> {
    let a: BTreeMap<&'static str, String> =
        base.settings().into_iter().collect();
    let b: BTreeMap<&'static str, String> =
        pert.settings().into_iter().collect();
    let mut keys: BTreeSet<&'static str> = a.keys().copied().collect();
    keys.extend(b.keys().copied());
    keys.into_iter().filter(|k| a.get(k) != b.get(k)).collect()
}

#[test]
fn astero_change_test_enforces_config_reach() {
    let mesa = mesa_dir();
    let ctrl = AsteroSearchControls::default();
    let params = AsteroParamSet {
        initial_mass: 1.0,
        initial_y: 0.28,
        initial_feh: 0.0,
        alpha: 2.0,
        f_ov: 0.0,
        my_param1: 0.0,
        my_param2: 0.0,
        my_param3: 0.0,
    };
    let mut failures = Vec::new();
    let mut fixed_drops = Vec::new();

    for c in cases() {
        let (sj, ct) = base_entries(c.base);
        let base_extra = c.base_val.map(|v| (c.group, c.inlist_key, v));
        let (bdir, bpath) = write_inlist(sj, ct, base_extra);
        let (pdir, ppath) =
            write_inlist(sj, ct, Some((c.group, c.inlist_key, c.value)));
        let base_case = CaseConfig::read(&bpath, &mesa).expect("base read");
        let pert_case = CaseConfig::read(&ppath, &mesa).expect("pert read");

        let class = pert_case
            .report
            .lines
            .iter()
            .find(|l| {
                l.group == c.group
                    && (l.name == c.inlist_key || l.name == c.name)
            })
            .map(|l| &l.class);
        if !matches!(class, Some(Class::Honoured(_))) {
            failures.push(format!(
                "intake not Honoured for {}.{} = {}: {class:?}",
                c.group, c.name, c.value
            ));
            remove_inlist(bdir, bpath);
            remove_inlist(pdir, ppath);
            continue;
        }

        let b_prep = prepare_astero_trial_config(&base_case, &params, &ctrl);
        let p_prep = prepare_astero_trial_config(&pert_case, &params, &ctrl);
        let reaches = if c.extend_net {
            p_prep.extend_net_wired
        } else {
            !settings_diff(&b_prep.cfg, &p_prep.cfg).is_empty()
        };
        let drop = is_known_drop(c.name);
        if drop && reaches {
            fixed_drops.push(format!(
                "KNOWN_DROP FIXED: remove \"{}\" from astero is_known_drop",
                c.name
            ));
        } else if !drop && !reaches {
            failures.push(format!(
                "driver=astero control={}.{} dropped",
                c.group, c.name
            ));
        }

        remove_inlist(bdir, bpath);
        remove_inlist(pdir, ppath);
    }

    assert!(
        fixed_drops.is_empty() && failures.is_empty(),
        "failures:\n{}\nfixed_drops:\n{}",
        failures.join("\n"),
        fixed_drops.join("\n")
    );
}
