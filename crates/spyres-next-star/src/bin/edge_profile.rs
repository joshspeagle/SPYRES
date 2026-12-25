// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab: radiative and adiabatic gradients, mixing and hydrogen around the
//! convective-core edge of saved profiles (`#2222`).
//!
//! Usage: `edge_profile <capture_dir> <m_lo_msun> <m_hi_msun>
//! <profile.tsv>...`. For each profile, prints one row per face with mass
//! coordinate in `[m_lo, m_hi]`: face mass (Msun), cell mass below (Msun),
//! `grad_rad`, `grad_ad` (mass-weighted at the face, as in the MLT),
//! `grad_rad - grad_ad`, `D_mix` (cm^2 s^-1), and `X(h1)` of the cells
//! above and below the face.

use std::path::Path;

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{Exact, Real};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::physics::{face_convection, face_masses, CellData};
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::species::H1;
use spyres_next_star::StarConfig;

fn read_profile(
    path: &Path,
    like: &State,
) -> Result<State, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let rows: Vec<Vec<f64>> = text
        .lines()
        .skip(1)
        .map(|l| {
            l.split('\t')
                .map(|v| v.parse::<f64>())
                .collect::<Result<_, _>>()
        })
        .collect::<Result<_, _>>()?;
    let ns = like.x.n_species();
    let nz = rows.len();
    let mut x = SpeciesMajor::zeros(ns, nz);
    for (k, r) in rows.iter().enumerate() {
        for s in 0..ns {
            x.set(s, k, r[9 + s]);
        }
    }
    let col = |i: usize| rows.iter().map(|r| r[i]).collect::<Vec<f64>>();
    Ok(State {
        dm: col(2),
        ln_r: col(3),
        lum: col(4),
        ln_t: col(5),
        ln_rho: col(6),
        vel: None,
        j_rot: None,
        x,
        age: like.age,
        dt: like.dt,
        model_number: like.model_number,
        inner: like.inner,
        fields: Vec::new(),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let like = load_start(Path::new(&a[1]), 1)?;
    let (lo, hi): (f64, f64) = (a[2].parse()?, a[3].parse()?);
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg)?;
    for p in &a[4..] {
        let st = read_profile(Path::new(p), &like)?;
        let (d, _) = micro.evaluate(&st)?;
        let cells = CellData {
            trial: &st,
            derived: &d,
            net: None,
        };
        let m = face_masses(&st.dm);
        println!("# {p}");
        println!("m_face\tdm_below\tgrad_rad\tgrad_ad\tdiff\tD_mix\th1_above\th1_below");
        for k in 1..st.n_zones() {
            let mk = m[k] / M_SUN;
            if mk < lo || mk > hi {
                continue;
            }
            let (o, own) =
                (cells.plain::<Exact>(k - 1), cells.plain::<Exact>(k));
            let (_, f) = face_convection(
                &o,
                &own,
                st.dm[k - 1],
                st.dm[k],
                m[k],
                cfg.conv,
            );
            let (wo, wi) = (
                st.dm[k] / (st.dm[k - 1] + st.dm[k]),
                st.dm[k - 1] / (st.dm[k - 1] + st.dm[k]),
            );
            let gad = wo * o.grad_ad.val() + wi * own.grad_ad.val();
            println!(
                "{mk:.6}\t{:.3e}\t{:.6}\t{:.6}\t{:+.3e}\t{:.3e}\t{:.6}\t{:.6}",
                st.dm[k] / M_SUN,
                f.grad_rad.val(),
                gad,
                f.grad_rad.val() - gad,
                f.d_mix.val(),
                st.x.get(H1, k - 1),
                st.x.get(H1, k)
            );
        }
    }
    Ok(())
}
