// SPDX-License-Identifier: GPL-3.0-or-later
//! Writes every case declaration as JSON on standard output (`#2225`), for
//! the scoreboard, which applies them through the case intake's
//! `apply_declaration`.

fn main() {
    print!("{}", spyres_extras_next::declarations_json());
}
