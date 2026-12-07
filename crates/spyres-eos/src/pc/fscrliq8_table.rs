// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `eos/private/create_FSCRliq8_table.f90`
//! (`do_create_FSCRliq8_table` `:36-102` and `FSCRliq8` `:105-253`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::Path;

use spyres_math::{exp, exp10, log, log10, pow, pow2};
use spyres_utils::is_bad;

use crate::pc::excor_table::{
    EXCOR7_DLOG_GAME, EXCOR7_DLOG_RS, EXCOR7_LOG_GAME_MAX, EXCOR7_LOG_GAME_MIN,
    EXCOR7_LOG_RS_MAX, EXCOR7_LOG_RS_MIN,
};
use crate::types::EosError;

fn format_1pd26_16(val: f64) -> String {
    if val == 0.0 {
        return format!("{:>26}", "0.0000000000000000D+00");
    }
    let abs_v = val.abs();
    let exp10_i = log10(abs_v).floor() as i32;
    let scale = exp10((-exp10_i) as f64);
    let mut mant = abs_v * scale;
    if mant >= 10.0 {
        mant /= 10.0;
    }
    let sign = if val.is_sign_negative() { "-" } else { "" };
    format!("{:>26}", format!("{sign}{mant:.16}D{exp10_i:+03}"))
}

/// Evaluates the electron-ion screening fit `FSCRliq8(RS, GAME, Zion)`
/// verbatim from `eos/private/create_FSCRliq8_table.f90:105-253`.
///
/// Returns `[FSCR, USCR, PSCR, CVSCR, PDTSCR, PDRSCR]`.
///
/// # Errors
/// Returns [`EosError::InvalidState`] (`ierr = -1`) if `rs < 0.0`.
pub fn fscrliq8_table_point(
    rs: f64,
    game: f64,
    zion: f64,
) -> Result<[f64; 6], EosError> {
    const XRS: f64 = 0.0140047;
    const TINY: f64 = 1.0e-19;

    if rs < 0.0 {
        return Err(EosError::InvalidState {
            context: "FSCRliq8",
            detail: format!("negative RS={rs} (ierr=-1)"),
        });
    }
    if rs < TINY {
        return Ok([0.0; 6]);
    }

    let _sqr = rs.sqrt();
    let sqz1 = (1.0 + zion).sqrt();
    let sqz = zion.sqrt();
    let cdh0 = zion / 1.73205;
    let cdh = cdh0 * (sqz1 * sqz1 * sqz1 - sqz * sqz * sqz - 1.0);
    let sqg = game.sqrt();
    let zln = log(zion);
    let z13 = exp(zln / 3.0);
    let x = XRS / rs;
    let ctf = zion * zion * 0.2513 * (z13 - 1.0 + 0.2 / z13.sqrt());
    let p01 = 1.11 * exp(0.475 * zln);
    let p03 = 0.2 + 0.078 * zln * zln;
    let ptx = 1.16 + 0.08 * zln;
    let tx = pow(game, ptx);
    let txdg = ptx * tx / game;
    let txdgg = (ptx - 1.0) * txdg / game;
    let ty1 = 1.0 / (1.0e-3 * zion * zion + 2.0 * game);
    let ty1dg = -2.0 * ty1 * ty1;
    let ty1dgg = -4.0 * ty1 * ty1dg;
    let ty2 = 1.0 + 6.0 * rs * rs;
    let ty2dx = -(12.0 * rs * rs) / x;
    let ty2dxx = -(3.0 * ty2dx) / x;
    let ty = rs * rs * rs / ty2 * (1.0 + ty1);
    let tyx = 3.0 / x + ty2dx / ty2;
    let tydx = -(ty * tyx);
    let tydg = rs * rs * rs * ty1dg / ty2;
    let p1 = (zion - 1.0) / 9.0;
    let cor1 = 1.0 + p1 * ty;
    let cor1dx = p1 * tydx;
    let cor1dg = p1 * tydg;
    let cor1dxx = p1
        * (ty * (3.0 / (x * x) + (ty2dx / ty2) * (ty2dx / ty2) - ty2dxx / ty2)
            - tydx * tyx);
    let cor1dgg = p1 * rs * rs * rs * ty1dgg / ty2;
    let cor1dxg = -(p1 * tydg * tyx);
    let u0 = 0.78 * (game / zion).sqrt() * rs * rs * rs;
    let u0dx = -(3.0 * u0) / x;
    let u0dg = 0.5 * u0 / game;
    let u0dxx = -(4.0 * u0dx) / x;
    let u0dgg = -(0.5 * u0dg) / game;
    let u0dxg = -(3.0 * u0dg) / x;
    let d0dg = zion * zion * zion;
    let d0 = game * d0dg + 21.0 * rs * rs * rs;
    let d0dx = -(63.0 * rs * rs * rs) / x;
    let d0dxx = 252.0 * rs * rs * rs / (x * x);
    let cor0 = 1.0 + u0 / d0;
    let cor0dx = (u0dx - u0 * d0dx / d0) / d0;
    let cor0dg = (u0dg - u0 * d0dg / d0) / d0;
    let cor0dxx = (u0dxx - (2.0 * u0dx * d0dx + u0 * d0dxx) / d0
        + 2.0 * (d0dx / d0) * (d0dx / d0))
        / d0;
    let cor0dgg = (u0dgg - 2.0 * u0dg * d0dg / d0
        + 2.0 * u0 * (d0dg / d0) * (d0dg / d0))
        / d0;
    let cor0dxg = (u0dxg - (u0dx * d0dg + u0dg * d0dx) / d0
        + 2.0 * u0 * d0dx * d0dg / (d0 * d0))
        / d0;

    // Relativism
    let rele = (1.0 + x * x).sqrt();
    let q1 = 0.18 / zion.sqrt().sqrt();
    let q2 = 0.2 + 0.37 / zion.sqrt();
    let h1u = 1.0 + x * x / 5.0;
    let h1d = 1.0 + q1 * x + q2 * x * x;
    let h1 = h1u / h1d;
    let h1x = 0.4 * x / h1u - (q1 + 2.0 * q2 * x) / h1d;
    let h1dx = h1 * h1x;
    let h1dxx = h1dx * h1x
        + h1 * (0.4 / h1u - (0.4 * x / h1u) * (0.4 * x / h1u) - 2.0 * q2 / h1d
            + pow2((q1 + 2.0 * q2 * x) / h1d));
    let up = cdh * sqg + p01 * ctf * tx * cor0 * h1;
    let updx = p01 * ctf * tx * (cor0dx * h1 + cor0 * h1dx);
    let updg = 0.5 * cdh / sqg + p01 * ctf * (txdg * cor0 + tx * cor0dg) * h1;
    let updxx =
        p01 * ctf * tx * (cor0dxx * h1 + 2.0 * cor0dx * h1dx + cor0 * h1dxx);
    let updgg = -(0.25 * cdh) / (sqg * game)
        + p01 * ctf * (txdgg * cor0 + 2.0 * txdg * cor0dg + tx * cor0dgg) * h1;
    let updxg = p01
        * ctf
        * (txdg * (cor0dx * h1 + cor0 * h1dx)
            + tx * (cor0dxg * h1 + cor0dg * h1dx));
    let dn1 = p03 * sqg + p01 / rs * tx * cor1;
    let dn1dx = p01 * tx * (cor1 / XRS + cor1dx / rs);
    let dn1dg = 0.5 * p03 / sqg + p01 / rs * (txdg * cor1 + tx * cor1dg);
    let dn1dxx = p01 * tx / XRS * (2.0 * cor1dx + x * cor1dxx);
    let dn1dgg = -(0.25 * p03) / (game * sqg)
        + p01 / rs * (txdgg * cor1 + 2.0 * txdg * cor1dg + tx * cor1dgg);
    let dn1dxg = p01
        * (txdg * (cor1 / XRS + cor1dx / rs)
            + tx * (cor1dg / XRS + cor1dxg / rs));
    let dn = 1.0 + dn1 / rele;
    let dndx = dn1dx / rele - x * dn1 / (rele * rele * rele);
    let dndxx = (dn1dxx
        - ((2.0 * x * dn1dx + dn1) - 3.0 * x * x * dn1 / (rele * rele))
            / (rele * rele))
        / rele;
    let dndg = dn1dg / rele;
    let dndgg = dn1dgg / rele;
    let dndxg = dn1dxg / rele - x * dn1dg / (rele * rele * rele);
    let fscr = -(up / dn) * game;
    let fx = (up * dndx / dn - updx) / dn;
    let fxdg = ((updg * dndx + updx * dndg + up * dndxg
        - 2.0 * up * dndx * dndg / dn)
        / dn
        - updxg)
        / dn;
    let fdx = fx * game;
    let fg = (up * dndg / dn - updg) / dn;
    let fdg = fg * game - up / dn;
    let fdgdh = sqg * dndg / (dn * dn);
    let _ = fdgdh;
    let fdxx = ((up * dndxx + 2.0 * (updx * dndx - up * dndx * dndx / dn))
        / dn
        - updxx)
        / dn
        * game;
    let fdgg = 2.0 * fg
        + game
            * ((2.0 * dndg * (updg - up * dndg / dn) + up * dndgg) / dn
                - updgg)
            / dn;
    let fdxg = fx + game * fxdg;
    let uscr = game * fdg;
    let cvscr = -(game * game) * fdgg;
    let pscr = (x * fdx + game * fdg) / 3.0;
    let pdtscr = -(game * game) * (x * fxdg + fdgg) / 3.0;
    let pdrscr = (12.0 * pscr
        + x * x * fdxx
        + 2.0 * x * game * fdxg
        + game * game * fdgg)
        / 9.0;
    Ok([fscr, uscr, pscr, cvscr, pdtscr, pdrscr])
}

/// Formats and writes an `FSCRliq8` ASCII table file for integer ion charge
/// `i_zion` (`eos/private/create_FSCRliq8_table.f90:36-102`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if [`fscrliq8_table_point`] fails or
/// [`EosError::TableIo`] if creating or writing `fname` fails.
pub fn do_create_fscrliq8_table(
    fname: &Path,
    i_zion: i32,
) -> Result<(), EosError> {
    let zion = f64::from(i_zion);
    let nlog_rs = ((EXCOR7_LOG_RS_MAX - EXCOR7_LOG_RS_MIN) / EXCOR7_DLOG_RS
        + 1.0) as usize;
    let nlog_game = ((EXCOR7_LOG_GAME_MAX - EXCOR7_LOG_GAME_MIN)
        / EXCOR7_DLOG_GAME
        + 1.0) as usize;

    let file = File::create(fname).map_err(|e| EosError::TableIo {
        context: "do_create_fscrliq8_table",
        detail: format!("{}: {e}", fname.display()),
    })?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);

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
        "Zion",
    ] {
        let _ = write!(header, "{label:>14}");
    }
    writeln!(w, "{header}").map_err(|e| EosError::TableIo {
        context: "do_create_fscrliq8_table",
        detail: e.to_string(),
    })?;
    writeln!(
        w,
        "{nlog_rs:>10}    {EXCOR7_LOG_RS_MIN:>14.4}{EXCOR7_LOG_RS_MAX:>14.4}{EXCOR7_DLOG_RS:>14.4}\
         {nlog_game:>10}    {EXCOR7_LOG_GAME_MIN:>14.4}{EXCOR7_LOG_GAME_MAX:>14.4}{EXCOR7_DLOG_GAME:>14.4}{i_zion:>14}",
    )
    .map_err(|e| EosError::TableIo {
        context: "do_create_fscrliq8_table",
        detail: e.to_string(),
    })?;

    let mut cols_line = String::new();
    for col in [
        "logGAME", "FSCR", "USCR", "PSCR", "CVSCR", "PDTSCR", "PDRSCR", "RS",
        "GAME",
    ] {
        let _ = write!(cols_line, "{col:>26}");
    }

    let mut row_buf = String::with_capacity(256);
    for i in 0..nlog_rs {
        let log_rs = EXCOR7_LOG_RS_MIN + (i as f64) * EXCOR7_DLOG_RS;
        let rs = exp10(log_rs);
        let io_err = |e: std::io::Error| EosError::TableIo {
            context: "do_create_fscrliq8_table",
            detail: e.to_string(),
        };
        writeln!(w).map_err(io_err)?;
        writeln!(w, "       logRS").map_err(io_err)?;
        writeln!(w, "  {log_rs:>14.6}").map_err(io_err)?;
        writeln!(w).map_err(io_err)?;
        writeln!(w, "{cols_line}").map_err(io_err)?;
        for j in 0..nlog_game {
            let log_game = EXCOR7_LOG_GAME_MIN + (j as f64) * EXCOR7_DLOG_GAME;
            let game = exp10(log_game);
            if is_bad(game) {
                return Err(EosError::InvalidState {
                    context: "do_create_fscrliq8_table",
                    detail: format!("non-finite GAME at i={i}, j={j}"),
                });
            }
            let [fscr, uscr, pscr, cvscr, pdtscr, pdrscr] =
                fscrliq8_table_point(rs, game, zion)?;
            row_buf.clear();
            for v in
                [log_game, fscr, uscr, pscr, cvscr, pdtscr, pdrscr, rs, game]
            {
                row_buf.push_str(&format_1pd26_16(v));
            }
            writeln!(w, "{row_buf}").map_err(io_err)?;
        }
        writeln!(w).map_err(io_err)?;
    }
    let io_err = |e: std::io::Error| EosError::TableIo {
        context: "do_create_fscrliq8_table",
        detail: e.to_string(),
    };
    writeln!(w).map_err(io_err)?;
    writeln!(w).map_err(io_err)?;
    w.flush().map_err(io_err)
}

#[cfg(test)]
mod tests {
    use super::{do_create_fscrliq8_table, fscrliq8_table_point};
    use std::io::Read as _;

    #[test]
    fn smoke_fscrliq8_and_writer() {
        assert!(fscrliq8_table_point(-0.1, 1.0, 6.0).is_err());
        assert_eq!(fscrliq8_table_point(1e-25, 1.0, 6.0).unwrap(), [0.0; 6]);
        let vals = fscrliq8_table_point(0.1, 10.0, 6.0).unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));

        let tmp = std::env::temp_dir().join("spyres_fscrliq8_smoke.data");
        do_create_fscrliq8_table(&tmp, 6).unwrap();
        let mut head = [0u8; 256];
        let mut f = std::fs::File::open(&tmp).unwrap();
        let n = f.read(&mut head).unwrap();
        let prefix = String::from_utf8_lossy(&head[..n]);
        assert!(prefix.contains("Zion"));
        assert!(prefix.contains("351"));
        let _ = std::fs::remove_file(&tmp);
    }
}
