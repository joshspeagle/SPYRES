// SPDX-License-Identifier: GPL-3.0-or-later
//! The element-diffusion operator's study on captured states of
//! `1.5M_with_diffusion` (`#2225`), outside the test run: the registered
//! comparison against the frozen engine's `do_solve_diffusion` and the
//! converged discretisation, and the cost of each part. The asserting
//! tests are in `tests/diffusion_operator.rs`.
//!
//! Usage: `SPYRES_DIFFUSION_CAPTURES=<capture dir> cargo run --release
//! --example diffusion_operator_study [study|cost|first]`;
//! `DIFF_STATE=<model>` picks one state (`all` for every state in the
//! cost). `first` runs the default step on models 2 to 20 (window
//! `p1_m2-20`) and the registered marks on models 3, 5, 10 and 20.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::manual_midpoint,
    clippy::range_plus_one
)]

#[path = "../tests/support/diffusion_captures.rs"]
mod support;

use std::sync::Arc;

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::element_diffusion::operator::{
    advance, assemble, class_masses, face_coefficients, step, FaceCoefficients,
    Linear, StepControls,
};
use spyres_next_star::element_diffusion::{FaceControls, Paquette};
use support::{
    case, column, controls, converged, fmt, fmt_v, frozen_run, load, mark_b,
    maxloc, metric, reference, region, remapped, worst, CAPTURES_VAR, NAMES,
    STATES,
};

fn main() {
    let root = std::env::var(CAPTURES_VAR)
        .unwrap_or_else(|_| panic!("{CAPTURES_VAR}: the capture directory"));
    match std::env::args().nth(1).as_deref() {
        None | Some("study") => study(&root),
        Some("cost") => cost(&root),
        Some("first") => first(&root),
        Some(other) => panic!("unknown part {other}: study, cost or first"),
    }
}

/// The registered comparison at each captured step: MESA as run, the
/// one- and two-pass arms, the coefficient-reuse arms and the controller
/// at several substep counts, against the converged reference.
#[allow(clippy::too_many_lines)]
fn study(root: &str) {
    let c = controls();
    let nc = 8;
    let ctl = Arc::new(FaceControls::mesa_default(nc));
    let pq = Paquette::<Exact>::new();
    let sc = StepControls::default_controls();
    let pick = std::env::var("DIFF_STATE").ok();
    for (window, model, prev) in STATES {
        if pick.as_deref().is_some_and(|p| p != format!("{model}")) {
            continue;
        }
        let s = load(root, window, model);
        let dt = s.dt;
        let (lo, hi) = region(&s, &c);
        let mesa = frozen_run(&s, &c, lo, hi, dt, 1.0);
        let x0: Vec<f64> = mesa.x_init[lo * nc..(hi + 1) * nc].to_vec();
        let xmesa: Vec<f64> = mesa.x_final[lo * nc..(hi + 1) * nc].to_vec();
        let col = Arc::new(column(&s, &c, lo, hi, &mesa, dt));
        let m_star: f64 = s.m_face[0];
        println!(
            "== {window} m{model}: dt {:.3e} yr, region {lo}..={hi} ({} cells), \
             MESA {} substeps",
            dt / YEAR,
            hi - lo + 1,
            mesa.stats.steps_used
        );
        // The reference: everything recomputed in N calls, extrapolated.
        let conv = |calls: usize, _sub: usize| {
            converged(&col, &x0, dt, &ctl, &pq, calls)
        };
        let (c128, c256) = (conv(128, 2), conv(256, 2));
        let rich: Vec<f64> =
            c256.iter().zip(&c128).map(|(a, b)| 2.0 * a - b).collect();
        if model == 290 || model == 425 {
            let c512 = conv(512, 2);
            let rich2: Vec<f64> =
                c512.iter().zip(&c256).map(|(a, b)| 2.0 * a - b).collect();
            println!(
                "  reference floor, extrapolations (128,256) against (256,512): {}",
                fmt(&metric(&x0, &rich, &rich2, nc))
            );
        }
        let m_mesa = metric(&x0, &xmesa, &rich, nc);
        println!("  MESA as run: {}", fmt(&m_mesa));
        println!(
            "  MESA as run, mark b: {}",
            fmt_v(&mark_b(&x0, &xmesa, &rich, nc))
        );
        // Arms at one call, 16 substeps.
        let fc0 = face_coefficients::<Exact, _>(&col, &x0, &ctl, &pq)
            .expect("kernel");
        let lin0 = assemble(&col, &fc0, &x0);
        let predict = |lin: &Linear| {
            let mut xh = x0.clone();
            advance(lin, &mut xh, 0.5 * dt, 8).expect("advance");
            for k in 0..xh.len() / nc {
                let mut sum = 0.0;
                for i in 0..nc {
                    let v = &mut xh[k * nc + i];
                    *v = v.max(sc.floor * x0[k * nc + i]);
                    sum += *v;
                }
                for i in 0..nc {
                    xh[k * nc + i] /= sum;
                }
            }
            xh
        };
        let xh = predict(&lin0);
        let run = |lin: &Linear| {
            let mut x = x0.clone();
            advance(lin, &mut x, dt, 16).expect("advance");
            x
        };
        let arm = |name: &str, x: &[f64]| {
            let m = metric(&x0, x, &rich, nc);
            println!(
                "  {name}: worst {:.1e}, mark b {:.1e}; {}",
                worst(&m),
                mark_b(&x0, x, &rich, nc)
                    .iter()
                    .fold(0.0_f64, |a, &b| a.max(b)),
                fmt(&m)
            );
        };
        arm("frozen (1 pass)", &run(&lin0));
        arm(
            "frozen coefficients, composition at the predicted midpoint (1 pass)",
            &run(&assemble(&col, &fc0, &xh)),
        );
        let fch = face_coefficients::<Exact, _>(&col, &xh, &ctl, &pq)
            .expect("kernel");
        arm("midpoint (2 passes)", &run(&assemble(&col, &fch, &xh)));
        if let Some(pm) = prev {
            let sp = load(root, window, pm);
            let (plo, phi) = region(&sp, &c);
            let pmesa = frozen_run(&sp, &c, plo, phi, sp.dt, 1.0);
            let pcol = Arc::new(column(&sp, &c, plo, phi, &pmesa, sp.dt));
            let px0: Vec<f64> = pmesa.x_init[plo * nc..(phi + 1) * nc].to_vec();
            let fcp = face_coefficients::<Exact, _>(&pcol, &px0, &ctl, &pq)
                .expect("kernel");
            // Each face's coefficients as one row: v, then sigma.
            let width = nc + nc * nc;
            let rows = |f: &FaceCoefficients, n: usize| -> Vec<f64> {
                let (v, sg) = f.parts();
                (0..n)
                    .flat_map(|k| {
                        v[k * nc..(k + 1) * nc]
                            .iter()
                            .chain(&sg[k * nc * nc..(k + 1) * nc * nc])
                            .copied()
                            .collect::<Vec<_>>()
                    })
                    .collect()
            };
            let prow = rows(&fcp, phi - plo + 1);
            let now = rows(&fc0, hi - lo + 1);
            let mp = &sp.m_face[plo..=phi];
            let mn = &s.m_face[lo..=hi];
            let mapped = remapped(&prow, mp, mn, &col.dm, width);
            let fallback =
                mapped.iter().skip(1).filter(|m| m.is_none()).count();
            let mut prev_rows = now.clone();
            for (k, m) in mapped.iter().enumerate() {
                if let Some(r) = m {
                    prev_rows[k * width..(k + 1) * width].copy_from_slice(r);
                }
            }
            let fprev = FaceCoefficients::from_parts(
                nc,
                (0..hi - lo + 1)
                    .flat_map(|k| prev_rows[k * width..k * width + nc].to_vec())
                    .collect(),
                (0..hi - lo + 1)
                    .flat_map(|k| {
                        prev_rows[k * width + nc..(k + 1) * width].to_vec()
                    })
                    .collect(),
            );
            let fext = fc0.extrapolated(&fprev, dt / (2.0 * sp.dt));
            println!(
                "  previous call: model {pm}, dt {:.3e} yr; {fallback} faces held \
                 (moved by more than a cell or outside)",
                sp.dt / YEAR
            );
            arm(
                "extrapolated coefficients, composition at the predicted midpoint (1 pass)",
                &run(&assemble(&col, &fext, &xh)),
            );
            // The assembled operator extrapolated: the previous call's
            // blocks at its own composition, remapped by mass.
            let lprev = assemble(&pcol, &fcp, &px0);
            let bw = 2 * nc * nc;
            let brows = |l: &Linear, n: usize| -> Vec<f64> {
                let (bp, bq) = l.blocks();
                let nn = nc * nc;
                (0..n)
                    .flat_map(|k| {
                        bp[k * nn..(k + 1) * nn]
                            .iter()
                            .chain(&bq[k * nn..(k + 1) * nn])
                            .copied()
                            .collect::<Vec<_>>()
                    })
                    .collect()
            };
            let nprev = brows(&lprev, phi - plo + 1);
            let nnow = brows(&lin0, hi - lo + 1);
            let bmapped = remapped(&nprev, mp, mn, &col.dm, bw);
            let mut prow2 = nnow.clone();
            for (k, m) in bmapped.iter().enumerate() {
                if let Some(r) = m {
                    prow2[k * bw..(k + 1) * bw].copy_from_slice(r);
                }
            }
            let nn = nc * nc;
            let n_now = hi - lo + 1;
            let lprev_now = Linear::from_blocks(
                nc,
                col.dm.clone(),
                (0..n_now)
                    .flat_map(|k| prow2[k * bw..k * bw + nn].to_vec())
                    .collect(),
                (0..n_now)
                    .flat_map(|k| prow2[k * bw + nn..(k + 1) * bw].to_vec())
                    .collect(),
            );
            arm(
                "assembled operator extrapolated from the previous call (1 pass)",
                &run(&lin0.extrapolated(&lprev_now, dt / (2.0 * sp.dt))),
            );
            arm(
                "previous call's operator alone, remapped (0 passes)",
                &run(&lprev_now),
            );
        }
        // Point 1: the X_face,i / X_face,j and C/X part of the freezing,
        // alone: 16 calls with fresh kernel coefficients assembled at the
        // start composition, against 16 fully fresh calls.
        let held_ratio = {
            let mut x = x0.clone();
            for _ in 0..16 {
                let f = face_coefficients::<Exact, _>(&col, &x, &ctl, &pq)
                    .expect("kernel");
                advance(&assemble(&col, &f, &x0), &mut x, dt / 16.0, 2)
                    .expect("advance");
            }
            x
        };
        let fresh = conv(16, 2);
        println!(
            "  composition factors held at the start (16 calls), against all fresh: {}",
            fmt(&metric(&x0, &held_ratio, &fresh, nc))
        );
        println!(
            "  kernel coefficients held at the start (16 calls), against all fresh: {}",
            fmt(&metric(
                &x0,
                &{
                    let mut x = x0.clone();
                    for _ in 0..16 {
                        advance(&assemble(&col, &fc0, &x), &mut x, dt / 16.0, 2)
                            .expect("advance");
                    }
                    x
                },
                &fresh,
                nc
            ))
        );
        // The controller.
        for (name, ctrl) in [
            ("controlled", sc),
            (
                "controlled, 32 substeps",
                StepControls { substeps: 32, ..sc },
            ),
            (
                "controlled, 16 substeps",
                StepControls { substeps: 16, ..sc },
            ),
            ("controlled, 4 substeps", StepControls { substeps: 4, ..sc }),
            ("controlled, 2 substeps", StepControls { substeps: 2, ..sc }),
        ] {
            let mut x = x0.clone();
            let t0 = std::time::Instant::now();
            let st = step::<Exact, _>(&col, &mut x, dt, &ctl, &pq, &ctrl)
                .expect("step");
            let secs = t0.elapsed().as_secs_f64();
            let m = metric(&x0, &x, &rich, nc);
            let b = mark_b(&x0, &x, &rich, nc);
            let ratio: Vec<f64> =
                m.iter().zip(&m_mesa).map(|(o, r)| o.0 / r.0).collect();
            let mass0 = class_masses(&col.dm, &x0, nc);
            let mass1 = class_masses(&col.dm, &x, nc);
            let cons = (0..nc)
                .map(|i| (mass1[i] - mass0[i]).abs() / mass0[i])
                .fold(0.0, f64::max);
            let sum_x = (0..x.len() / nc)
                .map(|k| {
                    ((0..nc).map(|i| x[k * nc + i]).sum::<f64>() - 1.0).abs()
                })
                .fold(0.0, f64::max);
            let change: Vec<f64> = (0..nc)
                .map(|i| {
                    (0..x.len() / nc)
                        .map(|k| {
                            col.dm[k] * (x[k * nc + i] - x0[k * nc + i]).abs()
                        })
                        .sum()
                })
                .collect();
            let clip_m =
                st.clipped.iter().fold(0.0_f64, |a, &b| a.max(b)) / m_star;
            let clip_r = (0..nc)
                .map(|i| st.clipped[i] / change[i].max(1e-300))
                .fold(0.0, f64::max);
            println!(
                "  {name}: {} passes ({} sub-calls, {} retried, estimate {:.1e}), {secs:.2} s; \
                 worst {:.1e}; ratio to MESA (mark a, <= 0.1): {}; mark b (<= 1e-2): {}; \
                 class mass {cons:.1e} relative; sum X {sum_x:.1e}; moved {clip_m:.1e} M, \
                 {clip_r:.1e} of the class's change",
                st.passes,
                st.sub_calls,
                st.rejected,
                st.est,
                worst(&m),
                fmt_v(&ratio),
                fmt_v(&b)
            );
            println!(
                "    against MESA's own result (matching the frozen operator): worst {:.1e}",
                worst(&metric(&x0, &x, &xmesa, nc))
            );
            if name == "controlled" {
                majority_face(&x0, &x, &rich, nc, model);
                let mut x2 = x0.clone();
                let tight = StepControls {
                    tol: 1e-3,
                    substeps: 32,
                    max_sub_calls: 4096,
                    ..sc
                };
                let st2 =
                    step::<Exact, _>(&col, &mut x2, dt, &ctl, &pq, &tight)
                        .expect("step");
                println!(
                    "    converged in our own control (against tol 1e-3, 32 substeps, {} passes): \
                     worst {:.1e}, mark b {:.1e}",
                    st2.passes,
                    worst(&metric(&x0, &x, &x2, nc)),
                    mark_b(&x0, &x, &x2, nc).iter().fold(0.0_f64, |a, &b| a.max(b))
                );
            }
        }
    }
}

/// The faces where the most abundant class changes: per class the error
/// over its largest change at the two cells beside the face, and the
/// second difference of X there against the reference's.
fn majority_face(
    x0: &[f64],
    ours: &[f64],
    refx: &[f64],
    nc: usize,
    model: u64,
) {
    let n = x0.len() / nc;
    let b = |x: &[f64], k: usize| maxloc(&x[k * nc..(k + 1) * nc]);
    for k in 1..n {
        if b(x0, k) == b(x0, k - 1) {
            continue;
        }
        let lo = k.saturating_sub(2);
        let hi = (k + 1).min(n - 1);
        let mut worst_kink: f64 = 0.0;
        let mut worst_err: f64 = 0.0;
        for i in 0..nc {
            let big = (0..n)
                .map(|j| (refx[j * nc + i] - x0[j * nc + i]).abs())
                .fold(0.0_f64, f64::max);
            for j in lo + 1..hi {
                let d2 = |x: &[f64]| {
                    x[(j - 1) * nc + i] - 2.0 * x[j * nc + i]
                        + x[(j + 1) * nc + i]
                };
                worst_kink = worst_kink.max((d2(ours) - d2(refx)).abs() / big);
                worst_err = worst_err
                    .max((ours[j * nc + i] - refx[j * nc + i]).abs() / big);
            }
        }
        println!(
            "  m{model}: majority class changes at face {k} ({} to {}): error at the \
             cells beside it {worst_err:.1e}, second difference against the \
             reference's {worst_kink:.1e} (both over the class's largest change)",
            NAMES[b(x0, k - 1)],
            NAMES[b(x0, k)]
        );
    }
}

/// Registered metric 4: the median wall time of 20 calls of each part.
fn cost(root: &str) {
    let c = controls();
    let nc = 8;
    let only = std::env::var("DIFF_STATE").ok();
    for (window, model, _) in STATES {
        let pick = only.as_deref().map_or(model == 1 || model == 290, |m| {
            m == "all" || m == model.to_string()
        });
        if !pick {
            continue;
        }
        let s = load(root, window, model);
        let (lo, hi) = region(&s, &c);
        let fr = frozen_run(&s, &c, lo, hi, 1e3 * YEAR, 1.0);
        let x0: Vec<f64> = fr.x_init[lo * nc..(hi + 1) * nc].to_vec();
        let col = Arc::new(column(&s, &c, lo, hi, &fr, s.dt));
        let ctl = Arc::new(FaceControls::mesa_default(nc));
        let pq = Paquette::<Exact>::new();
        let median = |f: &mut dyn FnMut()| {
            let mut t: Vec<f64> = (0..20)
                .map(|_| {
                    let t0 = std::time::Instant::now();
                    f();
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.sort_by(f64::total_cmp);
            t[10]
        };
        let t_pass = median(&mut || {
            std::hint::black_box(
                face_coefficients::<Exact, _>(&col, &x0, &ctl, &pq)
                    .expect("kernel"),
            );
        });
        let fc = face_coefficients::<Exact, _>(&col, &x0, &ctl, &pq)
            .expect("kernel");
        let t_asm = median(&mut || {
            std::hint::black_box(assemble(&col, &fc, &x0));
        });
        let lin = assemble(&col, &fc, &x0);
        let adv = |k: usize| {
            median(&mut || {
                let mut x = x0.clone();
                advance(&lin, &mut x, s.dt, k).expect("advance");
                std::hint::black_box(x);
            })
        };
        let (t_adv, t_adv8, t_adv4, t_adv1) = (adv(16), adv(8), adv(4), adv(1));
        for sub in [16, 8] {
            let sc = StepControls {
                substeps: sub,
                ..StepControls::default_controls()
            };
            let mut passes = 0;
            let t_step = median(&mut || {
                let mut x = x0.clone();
                passes = step::<Exact, _>(&col, &mut x, s.dt, &ctl, &pq, &sc)
                    .expect("step")
                    .passes;
                std::hint::black_box(x);
            });
            println!(
                "m{model}: controlled step with {sub} substeps: {passes} passes, \
                 {t_step:.2} ms ({:.2} ms per pass)",
                t_step / f64::from(u32::try_from(passes).expect("passes"))
            );
        }
        println!(
            "m{model} ({} cells, threads {}): kernel pass {t_pass:.2} ms; assembly \
             {t_asm:.2} ms; advance with 16/8/4/1 substeps {t_adv:.2}/{t_adv8:.2}/\
             {t_adv4:.2}/{t_adv1:.2} ms",
            hi - lo + 1,
            std::env::var("SPYRES_NEXT_THREADS").unwrap_or_default()
        );
    }
}

/// The default step on models 2 to 20: sub-calls per model, and the
/// registered marks a and b on models 3, 5, 10 and 20.
fn first(root: &str) {
    let nc = 8;
    let ctl = Arc::new(FaceControls::mesa_default(nc));
    let pq = Paquette::<Exact>::new();
    let sc = StepControls::default_controls();
    let mut more = Vec::new();
    for model in 2..=20 {
        let c = case(root, "p1_m2-20", model);
        let mut x = c.x0.clone();
        let st = step::<Exact, _>(&c.col, &mut x, c.s.dt, &ctl, &pq, &sc)
            .expect("step");
        println!(
            "m{model}: dt {:.3e} yr, region {}..={}, {} sub-calls, {} retried, \
             {} passes, estimate {:.2e}",
            c.s.dt / YEAR,
            c.lo,
            c.hi,
            st.sub_calls,
            st.rejected,
            st.passes,
            st.est
        );
        if st.sub_calls > 1 {
            more.push(model);
        }
        if [3, 5, 10, 20].contains(&model) {
            let rich = reference(&c.col, &c.x0, c.s.dt, &ctl, &pq);
            let ours = metric(&c.x0, &x, &rich, nc);
            let mesa = metric(&c.x0, &c.xmesa, &rich, nc);
            let a: Vec<f64> =
                ours.iter().zip(&mesa).map(|(o, m)| o.0 / m.0).collect();
            let b = mark_b(&c.x0, &x, &rich, nc);
            let wa = a.iter().fold(0.0_f64, |p, &q| p.max(q));
            let wb = b.iter().fold(0.0_f64, |p, &q| p.max(q));
            println!(
                "  m{model} mark a (<= 0.1): {} -> {}; mark b (<= 1e-2): {} -> {}",
                fmt_v(&a),
                if wa <= 0.1 { "met" } else { "MISSED" },
                fmt_v(&b),
                if wb <= 1e-2 { "met" } else { "MISSED" }
            );
        }
    }
    println!(
        "models after model 1 with more than one sub-call: {} of 19 {more:?}",
        more.len()
    );
}
