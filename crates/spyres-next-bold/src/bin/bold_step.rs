// SPDX-License-Identifier: GPL-3.0-or-later
#![allow(clippy::many_single_char_names, clippy::too_many_lines)]
//! Solves one stored step: `bold_step <network> <zbase> <file> <reuse
//! threshold> <repeats>`. The file is a flat list of little-endian `f64`
//! (see `read`); the solution goes to `<file>.out` in the same order as the
//! guess, the rounds to standard output.

use spyres_next_bold::physics::{Physics, Point, NX};
use spyres_next_bold::round::{Fields, Kind, Solver, Step, Tables};
use spyres_next_bold::rules::{NG, NS};
use spyres_next_bold::star::Body;
use std::time::Instant;

struct Flat {
    v: Vec<f64>,
    at: usize,
}

impl Flat {
    fn f(&mut self) -> f64 {
        let v = self.v[self.at];
        self.at += 1;
        v
    }
    fn n(&mut self) -> usize {
        format!("{:.0}", self.f()).parse().unwrap_or(0)
    }
    fn a<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.f())
    }
}

/// Mass, mixing length, layered, mixed and outer pieces, strip flag, step
/// (s), junction, base, envelope abundances; per piece: ends, ends at the
/// two stages, upstream flag, `ln P, ln T, u` and abundances at the three
/// points; then the guess, per stage: surface pressure, base, envelope
/// abundances, knots, and per piece and point `y`, `x`.
fn read(d: &mut Flat) -> (Body, Step, Fields) {
    let body = Body::new(d.f(), d.f());
    let n = [d.n(), d.n(), d.n()];
    let strip = d.f() > 0.0;
    let h = d.f();
    let mut s = Step {
        h,
        h_heat: h,
        kind: Vec::new(),
        ends0: Vec::new(),
        ends: Vec::new(),
        upstream: Vec::new(),
        start: Vec::new(),
        start_x: Vec::new(),
        junction: d.f(),
        base0: d.f(),
        env0: d.a(),
        strip,
        edge0: 0.0,
        core0: [0.0; NX],
        core_strip: false,
    };
    for (n, k) in n.into_iter().zip([Kind::Layered, Kind::Mixed, Kind::Outer]) {
        s.kind.extend(vec![k; n]);
    }
    let n = s.kind.len();
    for _ in 0..n {
        s.ends0.push(d.a());
        s.ends.push([d.a(), d.a()]);
        s.upstream.push(d.f() > 0.0);
        s.start.push([d.a(), d.a(), d.a()]);
        s.start_x.push([d.a(), d.a(), d.a()]);
    }
    let mut f = Fields {
        knots: vec![[[0.0; 4]; NS]; n + 1],
        sites: vec![Default::default(); n],
        surface: [0.0; NS],
        base: [0.0; NS],
        env: [[0.0; NX]; NS],
        edge: [0.0; NS],
        core: [[0.0; NX]; NS],
    };
    for t in 0..NS {
        f.surface[t] = d.f();
        f.base[t] = d.f();
        f.env[t] = d.a();
        for k in &mut f.knots {
            k[t] = d.a();
        }
        for p in &mut f.sites {
            for q in &mut p[t] {
                q.y = d.a();
                q.x = d.a();
            }
        }
    }
    (body, s, f)
}

fn flat(f: &Fields) -> Vec<u8> {
    let mut o: Vec<f64> = Vec::new();
    for t in 0..NS {
        o.extend([f.surface[t], f.base[t]]);
        o.extend(f.env[t]);
        o.extend(f.knots.iter().flat_map(|k| k[t]));
        for s in f.sites.iter().flat_map(|p| &p[t]) {
            o.extend(s.y);
            o.extend(s.x);
        }
    }
    o.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Densities at the guess by inversion; the step driver predicts them.
fn densities(p: &Physics, s: &Step, f: &Fields) -> Result<Tables, String> {
    let mut t = Tables {
        sites: vec![Default::default(); s.kind.len()],
        special: Default::default(),
    };
    let find = |lp: f64, lt: f64, x: &[f64; NX], o: &mut Point| {
        let mut x = *x;
        for v in &mut x {
            *v = v.max(1e-30);
        }
        o.ln_rho = p.ln_rho_of_p(lp, lt, &x, p.ln_rho_guess(lp, lt, &x))?;
        Ok::<(), String>(())
    };
    let nin = s.kind.iter().filter(|k| **k != Kind::Outer).count();
    let base = s.kind.iter().filter(|k| **k == Kind::Layered).count();
    let c = spyres_next_bold::rules::Rules::default().c;
    for (k, kind) in s.kind.iter().enumerate() {
        for t_ in 0..NS {
            for i in 0..NG {
                let q = &f.sites[k][t_][i];
                let x = if *kind == Kind::Layered {
                    &q.x
                } else {
                    &f.env[t_]
                };
                let lp = if *kind == Kind::Outer {
                    let [lo, hi] = s.ends[k][t_];
                    let xc = f.knots[nin][t_][0];
                    xc + (lo + (hi - lo) * c[i]) * (f.surface[t_] - xc)
                } else {
                    q.y[0]
                };
                find(lp, q.y[1], x, &mut t.sites[k][t_][i])?;
            }
        }
    }
    for t_ in 0..NS {
        let k = &f.knots;
        let q = &mut t.special[t_];
        find(k[0][t_][0], k[0][t_][1], &f.sites[0][t_][0].x, &mut q[0])?;
        find(k[base][t_][0], k[base][t_][1], &f.env[t_], &mut q[1])?;
        let e = k[k.len() - 1][t_][1];
        find(f.surface[t_], e, &f.env[t_], &mut q[2])?;
    }
    Ok(t)
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let [_, net, z, file, chord, repeats] = &a[..] else {
        return Err(
            "bold_step <network> <zbase> <file> <reuse> <repeats>".into()
        );
    };
    let num = |s: &String| s.parse::<f64>().map_err(|e| e.to_string());
    let (z, chord) = (num(z)?, num(chord)?);
    let v = std::fs::read(file).map_err(|e| e.to_string())?;
    let v = v
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let mut d = Flat { v, at: 0 };
    let (body, step, guess) = read(&mut d);
    assert_eq!(d.at, d.v.len(), "file length");
    let phys = Physics::new(net, z)?;
    let tables = densities(&phys, &step, &guess)?;
    let mut times = Vec::new();
    for n in 0..repeats.parse::<usize>().map_err(|e| e.to_string())? {
        let mut f = guess.clone();
        let mut s = Solver::new(&phys, body, &step, tables.clone())?;
        let mut rounds = [0_u32; 2];
        let (mut good, mut last) = (false, f64::INFINITY);
        for it in 0..25 {
            let t = Instant::now();
            let used = good;
            let r = s.round(&mut f, used)?;
            rounds[usize::from(used)] += 1;
            let e = r.largest();
            if n == 0 {
                println!(
                    "round {it} reused {used} largest {e:.6e} damping {:.4} changes {:.3?} ms {:.3}",
                    r.damping,
                    r.changes,
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
            let full = r.damping >= 1.0 && !r.held;
            good = full && e < chord && (!used || e < 0.3 * last);
            last = e;
            if full && e < 1e-8 {
                break;
            }
        }
        times.push((rounds, s.seconds, s.scratch.slope_calls));
        if n == 0 {
            std::fs::write(format!("{file}.out"), flat(&f))
                .map_err(|e| e.to_string())?;
        }
    }
    times.sort_by(|a, b| {
        let t = |v: &[f64; 3]| v.iter().sum::<f64>();
        t(&a.1).total_cmp(&t(&b.1))
    });
    let (r, t, n) = times[times.len() / 2];
    let [a, b, c] = t.map(|v| v * 1e3);
    println!(
        "median step: full rounds {} reused {} | ms: tables {a:.2} matrix {b:.2} rest {c:.2} total {:.2} | slope calls {n}",
        r[0], r[1], a + b + c
    );
    Ok(())
}
