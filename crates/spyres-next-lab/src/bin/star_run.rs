// SPDX-License-Identifier: GPL-3.0-or-later
//! `star_run`: runs the first-star recipe from a captured start state
//! ([`spyres_next_lab::star_run`], which documents the usage).

#![forbid(unsafe_code)]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spyres_next_lab::star_run::run()
}
