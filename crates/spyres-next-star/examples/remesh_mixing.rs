// SPDX-License-Identifier: GPL-3.0-or-later
//! Numerical mixing of the star's remesh (`#2222`, lab probe).
//!
//! Reads a profile written by `star_run` (`profiles/profile_N.tsv`), takes
//! the inner boundary from the capture's first model, and remeshes the
//! state `cycles` times alternating a fine (`mesh_delta_coeff = fine`) and
//! a coarse (`coarse`) mesh, with no evolution in between. Prints, for the
//! hydrogen profile against mass from the centre, the L1 distance
//! `int |X(m) - X0(m)| dm` (Msun) after each cycle: the mass of hydrogen
//! moved by remeshing alone.
//!
//! Usage: `remesh_mixing <capture_dir> <profile.tsv> [cycles] [fine]
//! [coarse]`.

use std::path::Path;
use std::sync::Arc;

use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
use spyres_next_engine::dial::Accuracy;
use spyres_next_engine::mesh::Mesh;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::remesh::StarMesh;
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::wind_mesh::WindMesh;
use spyres_next_star::StarConfig;

fn read_profile(path: &Path, inner: &State) -> State {
    let text = std::fs::read_to_string(path).expect("profile");
    let rows: Vec<Vec<f64>> = text
        .lines()
        .skip(1)
        .map(|l| l.split('\t').map(|v| v.parse().expect("number")).collect())
        .collect();
    let nz = rows.len();
    let ns = rows[0].len() - 9;
    let mut x = SpeciesMajor::zeros(ns, nz);
    for (k, r) in rows.iter().enumerate() {
        for s in 0..ns {
            x.set(s, k, r[9 + s]);
        }
    }
    let col = |i: usize| rows.iter().map(|r| r[i]).collect::<Vec<f64>>();
    State {
        dm: col(2),
        ln_rho: col(6),
        ln_t: col(5),
        ln_r: col(3),
        lum: col(4),
        vel: None,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: inner.dt,
        model_number: 1,
        inner: inner.inner,
        fields: Vec::new(),
    }
}

/// `int |a(m) - b(m)| dm` (g) for piecewise-constant `a`, `b` on their
/// meshes, `m` from the centre.
#[allow(clippy::many_single_char_names)]
fn l1(a: &State, b: &State, s: usize) -> f64 {
    let edges = |st: &State| {
        let mut e = Vec::with_capacity(st.n_zones() + 1);
        let mut m = 0.0;
        e.push(0.0);
        for k in (0..st.n_zones()).rev() {
            m += st.dm[k];
            e.push(m);
        }
        e
    };
    let (ea, eb) = (edges(a), edges(b));
    let (na, nb) = (a.n_zones(), b.n_zones());
    let (mut i, mut j, mut m, mut sum) = (0, 0, 0.0, 0.0);
    while i < na && j < nb {
        let top = ea[i + 1].min(eb[j + 1]);
        let xa = a.x.get(s, na - 1 - i);
        let xb = b.x.get(s, nb - 1 - j);
        sum += (xa - xb).abs() * (top - m);
        m = top;
        if ea[i + 1] <= top {
            i += 1;
        }
        if eb[j + 1] <= top {
            j += 1;
        }
    }
    sum
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cap = load_start(Path::new(&args[1]), 1).expect("capture");
    let start = read_profile(Path::new(&args[2]), &cap);
    let cycles: usize = args.get(3).map_or(10, |v| v.parse().expect("n"));
    let fine: f64 = args.get(4).map_or(0.5, |v| v.parse().expect("fine"));
    let coarse: f64 = args.get(5).map_or(2.0, |v| v.parse().expect("c"));
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    let h1 = micro.net.species.h1;
    let mut s = start.clone();
    println!("start: {} cells", s.n_zones());
    for c in 1..=cycles {
        for delta in [fine, coarse] {
            mesh.controls.delta_coeff = delta;
            if let Some(plan) =
                <StarMesh as Mesh<Exact>>::plan(&mut mesh, &s, &budget)
                    .expect("plan")
            {
                let mut to = s.clone();
                <StarMesh as Mesh<Exact>>::remap(
                    &mut mesh,
                    &plan,
                    &s,
                    &mut to,
                    &mut CostCounters::default(),
                )
                .expect("remap");
                s = to;
            }
        }
        println!(
            "cycle {c}: {} cells, L1 hydrogen moved {:.3e} Msun",
            s.n_zones(),
            l1(&s, &start, h1) / M_SUN
        );
    }
}
