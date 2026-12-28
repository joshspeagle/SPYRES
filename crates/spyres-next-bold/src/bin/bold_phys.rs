// SPDX-License-Identifier: GPL-3.0-or-later
//! Physics service for experiments: reads batches of points on standard
//! input, writes the results on standard output (little-endian `f64`).
//!
//! Usage: `bold_phys <network file> <zbase> [pt]`. With `pt` the first
//! input column is `ln P` and each answer row starts with one extra value,
//! `ln rho`. Prints one text line
//! `<n_species> <n_out> <names...>`, then for each request `u32 n` followed
//! by `n` rows `ln rho, ln T, X[n_species]` answers `n` rows of
//! [`spyres_next_bold::physics::Physics::n_out`] values; a point outside
//! the tables answers a row of NaN and a message on standard error.
#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::process::ExitCode;

use rayon::prelude::*;
use spyres_next_bold::physics::Physics;
use spyres_next_net::provider::ZoneNet;

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let pt = a.get(3).is_some_and(|s| s == "pt");
    if a.len() != 3 + usize::from(pt) {
        return Err("usage: bold_phys <network file> <zbase> [pt]".to_owned());
    }
    let zbase: f64 = a[2].parse().map_err(|e| format!("zbase: {e}"))?;
    let phys = Physics::new(&a[1], zbase)?;
    let ns = phys.n_species();
    let first = usize::from(pt);
    let no = phys.n_out() + first;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let io = |e: std::io::Error| e.to_string();
    writeln!(stdout, "{ns} {no} {}", phys.names().join(" ")).map_err(io)?;
    stdout.flush().map_err(io)?;
    loop {
        let mut nb = [0_u8; 4];
        if stdin.read_exact(&mut nb).is_err() {
            return Ok(());
        }
        let n = u32::from_le_bytes(nb) as usize;
        let mut buf = vec![0_u8; n * (ns + 2) * 8];
        stdin.read_exact(&mut buf).map_err(io)?;
        let inp: Vec<f64> = buf
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let mut out = vec![0.0_f64; n * no];
        out.par_chunks_mut(no)
            .zip(inp.par_chunks(ns + 2))
            .with_min_len(8)
            .for_each_init(
                || (phys.workspace(), ZoneNet::default()),
                |(ws, zn), (o, i)| {
                    let x = &i[2..];
                    let r = if pt {
                        let g = phys.ln_rho_guess(i[0], i[1], x);
                        phys.ln_rho_of_p(i[0], i[1], x, g)
                    } else {
                        Ok(i[0])
                    };
                    let r = r.and_then(|lr| {
                        if pt {
                            o[0] = lr;
                        }
                        phys.eval(lr, i[1], x, ws, zn, &mut o[first..])
                    });
                    if let Err(e) = r {
                        eprintln!("ln rho {} ln T {}: {e}", i[0], i[1]);
                        o.fill(f64::NAN);
                    }
                },
            );
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        stdout.write_all(&bytes).map_err(io)?;
        stdout.flush().map_err(io)?;
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
