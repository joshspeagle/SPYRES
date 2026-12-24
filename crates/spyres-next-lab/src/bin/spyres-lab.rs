// SPDX-License-Identifier: GPL-3.0-or-later
//! `spyres-lab`: command-line entry for `v0.3.0` experiments (`#2205`).

#![forbid(unsafe_code)]

fn main() {
    println!("spyres-lab {}", spyres_next_lab::LAB_VERSION);
}
