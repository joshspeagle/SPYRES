// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `inlist/populate.rs` (`#[cfg(test)] #[path]`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::inlist::parser::InlistBundle;

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempInlistDir(PathBuf);

impl TempInlistDir {
    fn new(tag: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_inlist_populate_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp inlist dir");
        Self(dir)
    }

    fn write_controls(&self, name: &str, body: &str) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, format!("&controls\n{body}\n/\n")).expect("write inlist");
        p
    }
}

impl Drop for TempInlistDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn atm_controls_accept_trailing_ascii_spaces_and_reject_tabs_leading_or_case() {
    let dir = TempInlistDir::new("atm_trim");
    let valid_path = dir.write_controls(
        "valid",
        "  atm_option = 'T_tau   '\n  \
         atm_table = 'tau_100  '\n  \
         atm_off_table_option = 'T_tau  '\n  \
         atm_T_tau_relation = 'Eddington  '\n  \
         atm_T_tau_opacity = 'varying '",
    );
    let valid = InlistBundle::from_file(&valid_path)
        .expect("trailing ASCII spaces must match upstream select case");
    assert_eq!(valid.controls.atm_option, AtmOption::TTau);
    assert_eq!(valid.controls.atm_table, "tau_100");
    assert_eq!(valid.controls.atm_off_table_option, "T_tau");
    assert_eq!(
        valid.controls.atm_t_tau_relation,
        AtmTTauRelation::Eddington
    );
    assert_eq!(valid.controls.atm_t_tau_opacity, AtmTTauOpacity::Varying);
    assert_eq!(
        atm_table_id(&valid.controls.atm_table),
        Some(spyres_atm::ATM_TABLE_TAU_100)
    );

    for (idx, body) in [
        "  atm_option = ' T_tau'",
        "  atm_option = \"T_tau\t\"",
        "  atm_option = 't_tau'",
        "  atm_off_table_option = ' T_tau'",
        "  atm_off_table_option = \"T_tau\t\"",
        "  atm_off_table_option = 't_tau'",
        "  atm_T_tau_relation = ' Eddington'",
        "  atm_T_tau_relation = \"Eddington\t\"",
        "  atm_T_tau_relation = 'eddington'",
        "  atm_T_tau_opacity = ' varying'",
        "  atm_T_tau_opacity = \"varying\t\"",
        "  atm_T_tau_opacity = 'Varying'",
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.write_controls(&format!("invalid_{idx}"), body);
        let err = InlistBundle::from_file(&p).expect_err(
            "leading whitespace, trailing tab, or wrong case must fail",
        );
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "case {idx} ({body}): got {err:?}"
        );
    }

    let tab_table =
        dir.write_controls("tab_table", "  atm_table = \"tau_100\t\"");
    let tab_bundle = InlistBundle::from_file(&tab_table).unwrap();
    assert_eq!(tab_bundle.controls.atm_table, "tau_100\t");
    assert_eq!(atm_table_id(&tab_bundle.controls.atm_table), None);
}
