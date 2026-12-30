// SPDX-License-Identifier: GPL-3.0-or-later
//! `binary_case_run`: the lab's `binary_run` with the case's star hooks
//! (`#2225`). Arguments and `STAR_*` variables are `binary_run`'s
//! ([`spyres_next_lab::binary_run`]); in `--inlist` mode the star hooks of
//! the case are attached (named by `STAR_CASE_NAME` when set, for a copy of
//! its files, else by each star inlist's parent directory), and a case
//! without hooks here runs as under `binary_run`.

#![forbid(unsafe_code)]

use spyres_extras_next::{hooks_for, CaseValues};
use spyres_next_lab::intake::Report;

/// The intake's values of the case's `&controls` entries, then its
/// `&star_job` ones.
struct FromReport<'a>(&'a Report);

impl CaseValues for FromReport<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .or_else(|| {
                self.0
                    .lines
                    .iter()
                    .find(|l| l.group == "star_job" && l.name == name)
            })
            .or_else(|| {
                self.0
                    .lines
                    .iter()
                    .find(|l| l.group == "kap" && l.name == name)
            })
            .map(|l| l.value.clone())
    }

    fn case_dir(&self) -> Option<&std::path::Path> {
        self.0.header.parent()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let double_bh_ignore_rlof =
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ignore_for_star = std::sync::Arc::clone(&double_bh_ignore_rlof);
    let ignore_for_bin = std::sync::Arc::clone(&double_bh_ignore_rlof);
    spyres_next_lab::binary_run::run_with_hooks_and_extras(
        &args,
        Some(&move |case: &str, report: &Report| {
            if case == "double_bh" {
                let bw = spyres_extras_next::w2_hooks::BrottWind::from_values(
                    &FromReport(report),
                )?
                .with_ignore_rlof_flag(std::sync::Arc::clone(&ignore_for_star));
                return Ok(Some(Box::new(bw)));
            }
            hooks_for(case, &FromReport(report))
        }),
        Some(&move |case: &str| {
            if case == "double_bh" {
                return Ok(Some(Box::new(
                    spyres_extras_next::w2_hooks::DoubleBhExtras::new(
                        std::sync::Arc::clone(&ignore_for_bin),
                    ),
                )));
            }
            Ok(None)
        }),
    )
}
