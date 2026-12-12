// SPDX-License-Identifier: GPL-3.0-or-later
//! Runs the standalone ADIPLS program (`adipls.c.d.x`) port in the current
//! directory: `adipls_program < adipls.c.pruned.in > stdout`.

use std::io::Read;

fn main() {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .expect("read standard input");
    let dir = std::env::current_dir().expect("working directory");
    match spyres_adipls::run_adipls_program(&input, dir, None) {
        Ok(_) => {}
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
