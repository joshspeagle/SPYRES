// SPDX-License-Identifier: GPL-3.0-or-later
//! `multi_stars_run`: `&multi_stars_job` CLI driver
//! ([`spyres_next_lab::multi_stars`]).

#![forbid(unsafe_code)]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    spyres_next_lab::multi_stars::run_cli(&args)
}
