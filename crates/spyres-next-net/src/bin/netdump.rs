#![allow(
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::semicolon_if_nothing_returned
)]
//! Lab check (#2228): writes every output bit of `eval_zone` and of the
//! batch provider (two calls, the second hitting the per-zone memo) on
//! captured `basic.net` states, so that two builds can be compared with
//! `cmp`. Usage: `netdump <capture_dir> <every> <out.bin>`; with
//! the exact policy.
use std::io::Write as _;
use std::path::PathBuf;

use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::{CompiledNetwork, NetHints, ZoneNet};
use spyres_next_net::states::load;
use spyres_next_num::{CostCounters, Exact};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    let every: usize = a[2].parse().unwrap();
    let g = spyres_net::NetGeneralInfo::from_name("basic.net").unwrap();
    let zones = load(&dir, &g, every, 0.0);
    let net = CompiledNetwork::from_name("basic.net").unwrap();
    let ni = net.species().len();
    let mut ws = net.workspace();
    let mut zn = ZoneNet::default();
    let mut buf: Vec<u8> = Vec::new();
    let put = |v: f64, buf: &mut Vec<u8>| {
        buf.extend_from_slice(&v.to_bits().to_le_bytes())
    };
    for z in &zones {
        let ln_t = z.log_t * spyres_const::LN10;
        let ln_rho = z.log_rho * spyres_const::LN10;
        net.eval_zone::<Exact>(
            &mut ws, &z.x, ln_rho, ln_t, z.abar, z.zbar, [0.0; 3], &mut zn,
        )
        .unwrap();
        for v in [
            zn.eps_nuc,
            zn.d_eps_d_ln_t,
            zn.d_eps_d_ln_rho,
            zn.eps_neu_total,
        ] {
            put(v, &mut buf);
        }
        for v in zn
            .dydt
            .iter()
            .chain(&zn.d_dydt_d_ln_t)
            .chain(&zn.d_dydt_d_ln_rho)
            .chain(&zn.d_eps_dy)
            .chain(&zn.jac)
        {
            put(*v, &mut buf);
        }
    }
    // Batch path in chunks of 16, twice with the same hints.
    let chunk = 16;
    let mut hints: Vec<NetHints> = Vec::new();
    for _pass in 0..2 {
        for (c, zs) in zones.chunks(chunk).enumerate() {
            let n = zs.len();
            let mut b = ThermoBatch::default();
            b.first_zone = c * chunk;
            b.ln_rho =
                zs.iter().map(|z| z.log_rho * spyres_const::LN10).collect();
            b.ln_t = zs.iter().map(|z| z.log_t * spyres_const::LN10).collect();
            b.abar = zs.iter().map(|z| z.abar).collect();
            b.zbar = zs.iter().map(|z| z.zbar).collect();
            let mut x = SpeciesMajor::zeros(ni, n);
            for (k, z) in zs.iter().enumerate() {
                for s in 0..ni {
                    x.set(s, k, z.x[s]);
                }
            }
            b.x = x;
            if hints.len() <= c {
                hints.push(NetHints::default());
            }
            let mut out = NetOut::default();
            Provider::<Exact>::eval_batch(
                &net,
                BatchKey::new(0, c as u32),
                &b,
                &mut out,
                &mut hints[c],
                &mut CostCounters::default(),
            )
            .unwrap();
            for v in out
                .eps_nuc
                .val
                .iter()
                .chain(&out.eps_nuc.d_ln_t)
                .chain(&out.eps_nuc.d_ln_rho)
                .chain(&out.eps_neu_nuc)
                .chain(&out.dydt)
                .chain(&out.d_dydt_d_ln_t)
                .chain(&out.d_dydt_d_ln_rho)
                .chain(&out.d_eps_dy)
                .chain(&out.jac)
            {
                put(*v, &mut buf);
            }
        }
    }
    std::fs::File::create(&a[3])
        .unwrap()
        .write_all(&buf)
        .unwrap();
    println!("zones {} bytes {}", zones.len(), buf.len());
}
