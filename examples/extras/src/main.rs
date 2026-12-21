// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal static-dispatch runner binary for `examples/extras/`
//! (`docs/design/rust-extras-loading.md`, Sections 2 and 3).

#![forbid(unsafe_code)]

use std::process::ExitCode;

use spyres_examples_extras::{dispatch_star_handler, LINKED_STAR_HANDLERS};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--list" => {
            for name in LINKED_STAR_HANDLERS {
                println!("{name}");
            }
            ExitCode::SUCCESS
        }
        [handler] => match dispatch_star_handler(handler) {
            Ok(_extras) => {
                println!("resolved handler: {handler}");
                ExitCode::SUCCESS
            }
            Err(msg) => {
                eprintln!("{msg}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: spyres-examples-extras (--list | <handler>)");
            ExitCode::from(2)
        }
    }
}
