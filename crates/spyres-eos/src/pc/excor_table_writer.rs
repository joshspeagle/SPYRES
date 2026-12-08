// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `eos/private/create_EXCOR7_table.f90::do_create_EXCOR7_table`
//! (`:35-88`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use spyres_math::exp10;
use spyres_utils::is_bad;

use crate::pc::excor_table::{
    excor7_table_point, EXCOR7_DLOG_GAME, EXCOR7_DLOG_RS, EXCOR7_LOG_GAME_MAX,
    EXCOR7_LOG_GAME_MIN, EXCOR7_LOG_RS_MAX, EXCOR7_LOG_RS_MIN,
};
use crate::types::EosError;

fn format_1pd26_16(val: f64) -> String {
    if val == 0.0 {
        return format!("{:>26}", "0.0000000000000000D+00");
    }
    let abs_v = val.abs();
    let s = format!("{abs_v:.16e}");
    let (mant_str, exp_str) =
        s.split_once('e').expect("scientific format contains e");
    let exp_i: i32 = exp_str.parse().expect("valid decimal exponent");
    let sign = if val.is_sign_negative() { "-" } else { "" };
    format!("{:>26}", format!("{sign}{mant_str}D{exp_i:+03}"))
}

/// Formats and writes an `EXCOR7.data` ASCII table covering
/// `logRS in [-3.5, 0.0]` (`d = 0.01`) and `logGAME in [-2.0, 4.0]` (`d = 0.01`)
/// (`eos/private/create_EXCOR7_table.f90:35-88`).
///
/// # Errors
/// Returns [`EosError::TableIo`] if creating or writing `fname` fails, or
/// [`EosError::InvalidState`] if `exp10(logGAME)` is non-finite.
pub fn do_create_excor7_table(fname: &Path) -> Result<(), EosError> {
    let nlog_rs = ((EXCOR7_LOG_RS_MAX - EXCOR7_LOG_RS_MIN) / EXCOR7_DLOG_RS
        + 1.0) as usize;
    let nlog_game = ((EXCOR7_LOG_GAME_MAX - EXCOR7_LOG_GAME_MIN)
        / EXCOR7_DLOG_GAME
        + 1.0) as usize;

    let file = File::create(fname).map_err(|e| EosError::TableIo {
        context: "do_create_excor7_table",
        detail: format!("{}: {e}", fname.display()),
    })?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    write_excor7_table(
        &mut w,
        nlog_rs,
        EXCOR7_LOG_RS_MIN,
        EXCOR7_LOG_RS_MAX,
        EXCOR7_DLOG_RS,
        nlog_game,
        EXCOR7_LOG_GAME_MIN,
        EXCOR7_LOG_GAME_MAX,
        EXCOR7_DLOG_GAME,
    )
    .map_err(|e| EosError::TableIo {
        context: "do_create_excor7_table",
        detail: format!("{}: {e}", fname.display()),
    })
}

#[allow(clippy::too_many_arguments)]
fn write_excor7_table<W: std::io::Write>(
    w: &mut W,
    nlog_rs: usize,
    log_rs_min: f64,
    log_rs_max: f64,
    dlog_rs: f64,
    nlog_game: usize,
    log_game_min: f64,
    log_game_max: f64,
    dlog_game: f64,
) -> Result<(), std::io::Error> {
    let mut header = String::new();
    for label in [
        "num logRS",
        "logRS min",
        "logRS max",
        "del logRS",
        "num logGAME",
        "logGAME min",
        "logGAME max",
        "del logGAME",
    ] {
        let _ = write!(header, "{label:>14}");
    }
    writeln!(w, "{header}")?;
    writeln!(
        w,
        "{nlog_rs:>10}    {log_rs_min:>14.4}{log_rs_max:>14.4}{dlog_rs:>14.4}\
         {nlog_game:>10}    {log_game_min:>14.4}{log_game_max:>14.4}{dlog_game:>14.4}{:>10}",
        0
    )?;

    let mut cols_line = String::new();
    for col in [
        "logGAME", "FXC", "UXC", "PXC", "CVXC", "SXC", "PDTXC", "PDRXC", "RS",
        "GAME",
    ] {
        let _ = write!(cols_line, "{col:>26}");
    }

    let mut row_buf = String::with_capacity(280);
    for i in 0..nlog_rs {
        let log_rs = log_rs_min + (i as f64) * dlog_rs;
        let rs = exp10(log_rs);
        writeln!(w)?;
        writeln!(w, "       logRS")?;
        writeln!(w, "  {log_rs:>14.6}")?;
        writeln!(w)?;
        writeln!(w, "{cols_line}")?;
        for j in 0..nlog_game {
            let log_game = log_game_min + (j as f64) * dlog_game;
            let game = exp10(log_game);
            if is_bad(game) {
                return Err(std::io::Error::other(format!(
                    "non-finite GAME at i={i}, j={j}"
                )));
            }
            let [fxc, uxc, pxc, cvxc, sxc, pdtxc, pdrxc] =
                excor7_table_point(rs, game);
            row_buf.clear();
            for v in
                [log_game, fxc, uxc, pxc, cvxc, sxc, pdtxc, pdrxc, rs, game]
            {
                row_buf.push_str(&format_1pd26_16(v));
            }
            writeln!(w, "{row_buf}")?;
        }
        writeln!(w)?;
    }
    writeln!(w)?;
    writeln!(w)?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::do_create_excor7_table;
    use std::io::Read as _;

    #[test]
    fn smoke_do_create_excor7_table() {
        let tmp = std::env::temp_dir().join("spyres_excor7_table_smoke.data");
        do_create_excor7_table(&tmp).unwrap();
        let mut head = [0u8; 256];
        let mut f = std::fs::File::open(&tmp).unwrap();
        let n = f.read(&mut head).unwrap();
        let prefix = String::from_utf8_lossy(&head[..n]);
        assert!(prefix.contains("num logRS"));
        assert!(prefix.contains("351"));
        let _ = std::fs::remove_file(&tmp);
    }
}
