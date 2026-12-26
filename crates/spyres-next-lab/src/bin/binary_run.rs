// SPDX-License-Identifier: GPL-3.0-or-later
//! `binary_run`: lockstep two-star binary driver CLI
//! ([`spyres_next_lab::binary_run`]).

#![forbid(unsafe_code)]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    spyres_next_lab::binary_run::run(&args)
}
