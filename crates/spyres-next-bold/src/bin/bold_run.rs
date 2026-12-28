// SPDX-License-Identifier: GPL-3.0-or-later
#![allow(clippy::many_single_char_names, clippy::too_many_lines)]
//! Runs a star from a stored start: `bold_run <network> <zbase> <file>
//! <log L to reach> <track file> [key=value ...]`. Keys: `change`, `reuse`,
//! `hold` (composition slopes twice a step), `tol`, `cold`
//! (no burning below this temperature, K),
//! `foot`, `mixed` (pieces of the envelope below the junction), `drop` (largest change of the core's hydrogen), `steps` (at most), `dump` (the last model to `<track>.end`), `radius` (stop at this log R), `quiet`.

use spyres_next_bold::march::{
    March, Outcome, Piece, Settings, Shared, Values, YEAR,
};
use spyres_next_bold::physics::{Physics, NX};
use spyres_next_bold::round::{Kind, Site};
use spyres_next_bold::rules::{Rules, NG};
use spyres_next_bold::star::{Body, MSUN};
use spyres_next_num::{Exact, MathPolicy};
use std::fmt::Write as _;
use std::time::Instant;

const RSUN: f64 = 6.957e10;

struct Flat(std::vec::IntoIter<f64>);

impl Flat {
    fn f(&mut self) -> f64 {
        self.0.next().unwrap_or(f64::NAN)
    }
    fn a<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.f())
    }
    fn n(&mut self) -> usize {
        format!("{:.0}", self.f()).parse().unwrap_or(0)
    }
    fn values(&mut self) -> Values {
        Values {
            ends: [self.a(), self.a()],
            sites: {
                let mut s = [Site::default(); NG];
                for q in &mut s {
                    q.y = self.a();
                }
                for q in &mut s {
                    q.x = self.a();
                }
                s
            },
        }
    }
}

fn num_of(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let [_, net, z, file, goal, track, keys @ ..] = &a[..] else {
        return Err("bold_run <network> <zbase> <file> <log L> <track>".into());
    };
    let num = |s: &str| s.parse::<f64>().map_err(|e| format!("{s}: {e}"));
    let mut set = Settings::default();
    let (mut quiet, mut dump) = (false, false);
    let mut phys_cold = 1.0e6;
    let (mut most, mut wide) = (1000.0, f64::INFINITY);
    for k in keys {
        let (k, v) = k.split_once('=').ok_or("key=value")?;
        let v = num(v)?;
        match k {
            "change" => set.change = v,
            "reuse" => set.reuse = v,
            "hold" => set.slopes_every_round = v == 0.0,
            "tol" => set.tolerance = v,
            "cold" => phys_cold = v,
            "drop" => set.core_change[0] = v,
            "share" => set.core_change[1] = v,
            "foot" => set.foot = v,
            "mixed" => {
                set.mixed_pieces = format!("{v:.0}").parse().unwrap_or(4);
            }
            "steps" => most = v,
            "radius" => wide = v,
            "dump" => dump = v != 0.0,
            "quiet" => quiet = v != 0.0,
            _ => return Err(format!("unknown key {k}")),
        }
    }
    let raw = std::fs::read(file).map_err(|e| e.to_string())?;
    let v: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let mut d = Flat(v.into_iter());
    let body = Body::new(d.f(), d.f());
    let (n_in, n_out, outer) = (d.n(), d.n(), d.n());
    let (junction, age, h) = (d.f(), d.f(), d.f());
    let mut shared = Shared {
        surface: d.f(),
        base: junction,
        env: d.a::<NX>(),
        edge: 0.0,
        core: [0.0; NX],
    };
    let mut pieces: Vec<Piece> = (0..n_in + n_out)
        .map(|k| Piece {
            kind: if k < n_in { Kind::Layered } else { Kind::Outer },
            span: d.a(),
            pinned: false,
            now: d.values(),
            rate: d.values(),
        })
        .collect();
    // a mixed core: its pieces come first, ends as fractions of its edge
    if d.0.len() == 2 + NX {
        for p in pieces.iter_mut().take(d.n()) {
            p.kind = Kind::Core;
        }
        shared.edge = d.f();
        shared.core = d.a();
    }
    if d.0.len() != 0 || pieces.iter().any(|p| !p.span[1].is_finite()) {
        return Err("file length".into());
    }
    let mut phys = Physics::new(net, num(z)?)?;
    phys.set_burning_floor(phys_cold);
    let goal = num(goal)?;
    let clock = Instant::now();
    let mut m =
        March::new(&phys, body, set, age, h, pieces, shared, junction, outer)?;
    if h == 0.0 {
        m.settle()?;
    }
    let sun = MSUN / body.mass;
    let h0 = m.total(0);
    let mut out = String::from(
        "# step age_yr h_yr logL logR lnTc base_m Xs change fuel_error core_m Xc pieces\n",
    );
    let mut bad = 0;
    let mut ended = None;
    while num_of(m.tally.steps) < most {
        if bad == 9 {
            ended = Some("nine failed tries in a row".into());
            break;
        }
        let tried = m.advance().unwrap_or_else(|e| {
            ended = Some(e);
            Outcome::Again("stopped")
        });
        if ended.is_some() {
            break;
        }
        match tried {
            Outcome::Kept(ch) => {
                bad = 0;
                let e = m.pieces[m.pieces.len() - 1].now.ends[1];
                let lum = Exact::log10(e[3] / sun);
                let r = Exact::exp(e[2]) * body.m13() / RSUN;
                let base = m.shared.base;
                let base = if m.mixed() { base * base.sqrt() } else { 1.0 };
                let core = m.shared.edge * m.shared.edge.sqrt();
                let xc = m.pieces[0].now.sites[0].x[0];
                let fuel = (m.total(0) - h0) / m.tally.burnt - 1.0;
                let _ = writeln!(
                    out,
                    "{} {:.9e} {:.4e} {lum:.6} {:.6} {:.6} {base:.6} {:.6} {ch:.4} {fuel:.2e} {core:.6} {xc:.6e} {}",
                    m.tally.steps,
                    m.age / YEAR,
                    m.h / YEAR,
                    Exact::log10(r),
                    m.pieces[0].now.ends[0][1],
                    m.shared.env[0],
                    m.pieces.len(),
                );
                if lum > goal || Exact::log10(r) > wide {
                    break;
                }
            }
            Outcome::Again(why) if !quiet => {
                println!("step {}: {why}", m.tally.steps + 1);
            }
            Outcome::Failed(why) => {
                bad += 1;
                println!("step {} failed: {why}", m.tally.steps + 1);
            }
            Outcome::Again(_) => {}
        }
    }
    let wall = clock.elapsed().as_secs_f64();
    std::fs::write(track, out).map_err(|e| e.to_string())?;
    if dump {
        let mut o = String::from("# piece kind u lnP lnT w l X...\n");
        for (k, p) in m.pieces.iter().enumerate() {
            for (c, q) in Rules::default().c.iter().zip(&p.now.sites) {
                let mut u = p.span[0] + (p.span[1] - p.span[0]) * c;
                if p.kind == Kind::Core {
                    u *= m.shared.edge;
                }
                let _ = write!(o, "{k} {} {u:.9e}", p.kind as u8);
                for v in q.y.iter().chain(&q.x) {
                    let _ = write!(o, " {v:.9e}");
                }
                o.push('\n');
            }
        }
        std::fs::write(format!("{track}.end"), o).map_err(|e| e.to_string())?;
    }
    let t = m.tally;
    let [a, b, c] = t.seconds;
    let n = t.rounds[0] + t.rounds[1];
    println!(
        "steps {} rounds {n} (new matrix {}, reused {}) failed {} redone {} moved {} | \
         wall {wall:.3} s = tables {a:.3} matrix {b:.3} rest {c:.3} driver {:.3} | \
         ms per round {:.2} | point calls {} slope calls {}",
        t.steps,
        t.rounds[0],
        t.rounds[1],
        t.failed,
        t.redone,
        t.moved,
        wall - a - b - c,
        1e3 * wall / num_of(n),
        t.calls[0],
        t.calls[1],
    );
    ended.map_or(Ok(()), Err)
}
