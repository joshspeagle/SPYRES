// SPDX-License-Identifier: GPL-3.0-or-later
//! `case_run`: the lab's `star_run` with the case's hooks (`#2225`).
//! Arguments and `STAR_*` variables are `star_run`'s
//! ([`spyres_next_lab::star_run`]); in a case run (`STAR_INLISTS`) the
//! hooks of the case are attached (the case named by `STAR_CASE_NAME`
//! when set, for a copy of its files, else by the header inlist's
//! directory), and a case without hooks here runs as under `star_run`.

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
                // `&star_job` entries a hook reads (such as `tau_factor`'s).
                self.0
                    .lines
                    .iter()
                    .find(|l| l.group == "star_job" && l.name == name)
            })
            .map(|l| l.value.clone())
    }

    fn case_dir(&self) -> Option<&std::path::Path> {
        self.0.header.parent()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spyres_next_lab::star_run::run_with(Some(&|case: &str, report: &Report| {
        hooks_for(case, &FromReport(report))
    }))
}
