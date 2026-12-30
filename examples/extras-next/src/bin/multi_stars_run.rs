// SPDX-License-Identifier: GPL-3.0-or-later
//! `multi_stars_run`: `&multi_stars_job` CLI driver with case hooks attached.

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
            .map(|l| l.value.clone())
    }

    fn case_dir(&self) -> Option<&std::path::Path> {
        self.0.header.parent()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    spyres_next_lab::multi_stars::run_cli_with(
        &args,
        Some(&|case: &str, report: &Report| {
            hooks_for(case, &FromReport(report))
        }),
    )
}
