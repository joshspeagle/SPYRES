#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cloned_instead_of_copied,
    clippy::doc_markdown
)]
//! Probe (#2228): compiled approx21 flux program against the frozen Quad
//! right-hand side and a Quad evaluation of the same fluxes.
//!
//! Usage: `a21probe <capture_dir> <net> <every> <log10_t_min> <passes>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_const::{AVO, CLIGHT};
use spyres_math::Quad;
use spyres_net::approx21_dydt::approx21_dydt;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NUM_RVS,
};
use spyres_next_net::a21::{A21Balance, A21Program, A21Rates, Semantics};
use spyres_next_net::states::load;
use spyres_rates::ScreeningMode;

struct In {
    y: Vec<f64>,
    rs: Vec<f64>,
    rs_t: Vec<f64>,
    rs_r: Vec<f64>,
    t: f64,
    rho: f64,
    dt: f64,
    cp: f64,
    dy1: Vec<f64>,
    dy2: Vec<f64>,
}

fn eps_quad(mion: &[f64], d: &[f64]) -> f64 {
    let mut xx = Quad::ZERO;
    for (i, &v) in d.iter().enumerate() {
        xx += Quad::from_f64(v) * Quad::from_f64(mion[i]);
    }
    (-(Quad::from_f64(AVO) * Quad::from_f64(CLIGHT) * Quad::from_f64(CLIGHT))
        * xx)
        .to_f64()
}

fn frozen(
    g: &NetGeneralInfo,
    idx: &spyres_net::approx21::Approx21Indices,
    i: &In,
    d: &mut [Vec<f64>; 3],
) -> [f64; 3] {
    let ns = g.num_isos;
    for (k, r) in [&i.rs, &i.rs_t, &i.rs_r].iter().enumerate() {
        approx21_dydt(
            idx,
            &i.y,
            &i.rs,
            r,
            k > 0,
            g.fe56ec_fake_factor,
            g.min_t_for_fe56ec_fake_factor,
            g.fe56ec_n_neut,
            i.t,
            i.rho,
            &mut d[k][..ns],
        )
        .unwrap();
    }
    [
        eps_quad(&g.mion, &d[0][..ns]),
        eps_quad(&g.mion, &d[1][..ns]),
        eps_quad(&g.mion, &d[2][..ns]),
    ]
}

fn med(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    w.sort_by(f64::total_cmp);
    w[w.len() / 2]
}

#[derive(Default)]
struct St(Vec<f64>);
impl St {
    fn push(&mut self, v: f64) {
        self.0.push(v);
    }
    fn s(&self) -> String {
        if self.0.is_empty() {
            return "n=0".into();
        }
        let mut w = self.0.clone();
        w.sort_by(f64::total_cmp);
        let q = |p: f64| w[((w.len() - 1) as f64 * p) as usize];
        format!(
            "n={} p50={:.1e} p99={:.1e} max={:.1e}",
            w.len(),
            q(0.5),
            q(0.99),
            w[w.len() - 1]
        )
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).expect("net");
    let every: usize = a[3].parse().unwrap();
    let lt_min: f64 = a[4].parse().unwrap();
    let passes: usize = a[5].parse().unwrap();
    let zones = load(
        &PathBuf::from(&a[1]),
        &g,
        every,
        lt_min * spyres_const::LN10,
    );
    let rf = vec![1.0; g.num_reactions];
    let ns = g.num_isos;
    // A frozen evaluation per zone: sets the approx21 positions and leaves
    // the post-special screened rates in the work state.
    let ins: Vec<In> = zones
        .iter()
        .map(|z| {
            with_thread_local_work(&g, |w| {
                let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
                eval_net_with_work(
                    &g,
                    w,
                    &mut dydt[..ns],
                    false,
                    &z.x,
                    z.t,
                    z.log_t,
                    z.rho,
                    z.log_rho,
                    z.abar,
                    z.zbar,
                    z.z2bar,
                    z.ye,
                    0.0,
                    0.0,
                    0.0,
                    &rf,
                    1.0,
                    ScreeningMode::Chugunov,
                    g.use_3a_fl87,
                    false,
                )
                .expect("frozen");
                In {
                    y: w.y.clone(),
                    rs: w.rate_screened.clone(),
                    rs_t: w.rate_screened_dt.clone(),
                    rs_r: w.rate_screened_drho.clone(),
                    t: z.t,
                    rho: z.rho,
                    dt: z.dt,
                    cp: z.cp,
                    dy1: vec![0.0; w.rate_screened.len()],
                    dy2: vec![0.0; w.rate_screened.len()],
                }
            })
        })
        .collect();
    let idx = (*g.approx21_positions.read().unwrap()).unwrap();
    let prog = A21Program::compile(&g, A21Balance::AsMesa).expect("compile");
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let aion: Vec<f64> = g.chem_id[..ns]
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    eprintln!(
        "zones={} species={} traced terms={} fluxes={}",
        ins.len(),
        ns,
        prog.nterms,
        prog.nflux
    );

    // Accuracy.
    let mut o = prog.out();
    let mut fd: [Vec<f64>; 3] = [vec![0.0; ns], vec![0.0; ns], vec![0.0; ns]];
    let names = ["value", "d/dT", "d/drho"];
    let mut sp_new: [St; 3] = Default::default();
    let mut sp_frz: [St; 3] = Default::default();
    let mut sp_new_hi = St::default(); // species with gross/|value| > 1e3
    let mut sp_frz_hi = St::default();
    let mut e_new: [St; 3] = Default::default();
    let mut e_frz: [St; 3] = Default::default();
    let mut e_new_c = St::default();
    let mut e_frz_c = St::default();
    let mut kappa_e = St::default();
    let mut e_new_g = St::default();
    let mut e_frz_g = St::default();
    let mut e_new_m = St::default();
    let mut e_frz_m = St::default();

    let mut frz_vs_new = St::default();
    for i in &ins {
        prog.eval(
            &i.y,
            &A21Rates {
                rs: &i.rs,
                rs_t: &i.rs_t,
                rs_r: &i.rs_r,
                dy1: &i.dy1,
                dy2: &i.dy2,
            },
            i.t,
            Semantics::Frozen,
            false,
            &mut o,
        );
        let fe = frozen(&g, &idx, i, &mut fd);
        let (rd, rdt, rdr, re, ret, rer) =
            prog.eval_quad(&i.y, &i.rs, &i.rs_t, &i.rs_r, i.t, &g.mion);
        let (gross, ge) = prog.gross(&i.y, &i.rs, i.t);
        let refs = [&rd, &rdt, &rdr];
        let news = [&o.dydt, &o.dfdt, &o.dfdrho];
        for k in 0..3 {
            for s in 0..ns {
                let aion = aion[s];
                if k == 0 && i.dt * (rd[s] * aion).abs() < 1e-12 {
                    continue;
                }
                if k > 0 && i.dt * (rd[s] * aion).abs() < 1e-12 {
                    continue;
                }
                let sc = if k == 0 {
                    gross[s].max(rd[s].abs())
                } else {
                    refs[k][s].abs().max(1e-300)
                };
                let en = (news[k][s] - refs[k][s]).abs() / sc;
                let ef = (fd[k][s] - refs[k][s]).abs() / sc;
                sp_new[k].push(en);
                sp_frz[k].push(ef);
                if k == 0 {
                    frz_vs_new.push((news[0][s] - fd[0][s]).abs() / sc);
                    if gross[s] > 1e3 * rd[s].abs() {
                        sp_new_hi
                            .push((news[0][s] - rd[s]).abs() / rd[s].abs());
                        sp_frz_hi.push((fd[0][s] - rd[s]).abs() / rd[s].abs());
                    }
                }
            }
        }
        let er = [re, ret, rer];
        let en = [o.eps_total, o.deps_dt, o.deps_drho];
        let cp_cut = re.abs() > 0.0;
        if cp_cut {
            for k in 0..3 {
                let sc = er[k].abs().max(1e-300);
                e_new[k].push((en[k] - er[k]).abs() / sc);
                e_frz[k].push((fe[k] - er[k]).abs() / sc);
            }
            kappa_e.push(ge / re.abs());
            e_new_g.push((o.eps_total - re).abs() / ge);
            e_frz_g.push((fe[0] - re).abs() / ge);
            if i.dt * re.abs() / (i.cp * i.t) >= 1e-12 {
                e_new_m.push((o.eps_total - re).abs() / re.abs());
                e_frz_m.push((fe[0] - re).abs() / re.abs());
            }
            if ge > 10.0 * re.abs() {
                e_new_c.push((o.eps_total - re).abs() / re.abs());
                e_frz_c.push((fe[0] - re).abs() / re.abs());
            }
        }
    }
    println!("reference: the same fluxes, products and sums in Quad, energy from unrounded dY/dt");
    for k in 0..3 {
        println!("species {:7} new    {}", names[k], sp_new[k].s());
        println!("species {:7} frozen {}", names[k], sp_frz[k].s());
    }
    println!("  (value normalised by max(gross, |value|); derivatives by |ref|; cut dt*|dX/dt| >= 1e-12)");
    println!("species value, gross/|value| > 1e3, rel. to |value|: new {}  frozen {}", sp_new_hi.s(), sp_frz_hi.s());
    println!(
        "species value new vs frozen (gross-normalised): {}",
        frz_vs_new.s()
    );
    for k in 0..3 {
        println!("eps_total {:7} new    {}", names[k], e_new[k].s());
        println!("eps_total {:7} frozen {}", names[k], e_frz[k].s());
    }
    println!("eps cancellation sum|Q phi|/|eps|: {}", kappa_e.s());
    println!(
        "eps where sum|Q phi| > 10|eps|: new {}  frozen {}",
        e_new_c.s(),
        e_frz_c.s()
    );
    println!(
        "eps error / sum|Q phi|: new {}  frozen {}",
        e_new_g.s(),
        e_frz_g.s()
    );
    println!(
        "eps rel. error where dt|eps|/(Cp T) >= 1e-12: new {}  frozen {}",
        e_new_m.s(),
        e_frz_m.s()
    );

    // Speed: the three frozen dydt passes plus three Quad energy sums, against one fused pass.
    let (mut tf, mut tn) = (Vec::new(), Vec::new());
    let mut sink = 0.0;
    for _ in 0..passes {
        let t0 = Instant::now();
        for i in &ins {
            let e = frozen(&g, &idx, i, &mut fd);
            sink += e[0];
        }
        tf.push(t0.elapsed().as_secs_f64() * 1e6 / ins.len() as f64);
        let t0 = Instant::now();
        for i in &ins {
            prog.eval(
                &i.y,
                &A21Rates {
                    rs: &i.rs,
                    rs_t: &i.rs_t,
                    rs_r: &i.rs_r,
                    dy1: &i.dy1,
                    dy2: &i.dy2,
                },
                i.t,
                Semantics::Frozen,
                false,
                &mut o,
            );
            sink += o.eps_total;
        }
        tn.push(t0.elapsed().as_secs_f64() * 1e6 / ins.len() as f64);
    }
    std::hint::black_box(sink);
    let sp: Vec<f64> = tf.iter().zip(&tn).map(|(a, b)| a / b).collect();
    println!("speed: frozen 3x dydt + 3x Quad energy {:.3} us/zone; fused f64 pass {:.3} us/zone; speedup median {:.1} (min {:.1} max {:.1})",
        med(&tf), med(&tn), med(&sp), sp.iter().cloned().fold(f64::INFINITY, f64::min), sp.iter().cloned().fold(0.0, f64::max));
}
