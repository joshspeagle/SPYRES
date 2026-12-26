//! Network image checks (#2228, set-up time).
//!
//! `netstore <capture>[,<capture>...] <net>...`: for each network, loads (or builds) its
//! image, checks that it equals a fresh frozen build field by field, and
//! compares every output of the compiled network from the image against
//! the compiled network from the frozen definition on every captured zone
//! (exact and fast policies). Species the capture lacks get X = 1e-10.
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::NetGeneralInfo;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_net::store;
use spyres_next_num::{Exact, Fast};

fn bits(z: &ZoneNet) -> Vec<u64> {
    let mut v = vec![
        z.eps_nuc.to_bits(),
        z.d_eps_d_ln_rho.to_bits(),
        z.d_eps_d_ln_t.to_bits(),
        z.eps_neu_total.to_bits(),
    ];
    for a in [
        &z.d_eps_dy,
        &z.dydt,
        &z.d_dydt_d_ln_rho,
        &z.d_dydt_d_ln_t,
        &z.jac,
    ] {
        v.extend(a.iter().map(|x| x.to_bits()));
    }
    v
}

/// Zones of a capture with its compositions mapped by name to `g`
/// (species the capture lacks get X = 1e-10): (x, ln rho, ln T, model, k).
fn zones_for(
    dir: &Path,
    g: &NetGeneralInfo,
) -> Vec<(Vec<f64>, f64, f64, u64, usize)> {
    let cap = spyres_next_capture::Capture::open(dir).expect("capture");
    let cat = NuclideCatalog::builtin_ref();
    let names = &cap.manifest.species_names;
    let map: Vec<Option<usize>> = g
        .chem_id
        .iter()
        .map(|&c| {
            let nm = cat.get_by_id(c).unwrap().name.trim().to_string();
            names.iter().position(|s| *s == nm)
        })
        .collect();
    let mut out = Vec::new();
    for s in &cap.manifest.snapshots {
        let snap = cap.snapshot(s.star, s.model, s.call).expect("snapshot");
        let Ok(state) = snap.state_with_age(0.0) else {
            continue;
        };
        for k in 0..state.n_zones() {
            let x = map
                .iter()
                .map(|m| m.map_or(1e-10, |i| state.x.get(i, k)))
                .collect();
            out.push((x, state.ln_rho[k], state.ln_t[k], s.model, k));
        }
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cat = NuclideCatalog::builtin_ref();
    let cap_dirs: Vec<String> = a[1].split(',').map(str::to_string).collect();
    let mut all_ok = true;
    for net in &a[2..] {
        let t0 = Instant::now();
        let im = store::image(net);
        let t_img = t0.elapsed().as_secs_f64();
        let Some(im) = im else {
            println!("{net}: no image: {:?}", store::source_log().last());
            all_ok = false;
            continue;
        };
        let fresh = store::build_image(net).unwrap();
        let same_def =
            store::encode_for_test(&im) == store::encode_for_test(&fresh);
        let g = &im.g;
        let net_img = CompiledNetwork::new(Arc::clone(&im.g)).unwrap();
        let net_frz = CompiledNetwork::new(Arc::new(
            NetGeneralInfo::from_name(net).unwrap(),
        ))
        .unwrap();
        let mut zones = Vec::new();
        for d in &cap_dirs {
            zones.extend(zones_for(Path::new(d), g));
        }
        let ln10 = spyres_const::LN10;
        let hot = zones
            .iter()
            .filter(|z| z.2 / ln10 > 7.0 && z.1 / ln10 > 1.0)
            .count();
        let (tmax, rmax) = zones.iter().fold((0f64, f64::MIN), |(t, r), z| {
            (t.max(z.2 / ln10), r.max(z.1 / ln10))
        });
        println!(
            "{net}: zones {} (log T > 7 and log rho > 1: {hot}; max log T {tmax:.3}, max log rho {rmax:.3})",
            zones.len()
        );
        let (mut wa, mut wb) = (net_img.workspace(), net_frz.workspace());
        let (mut oa, mut ob) = (ZoneNet::default(), ZoneNet::default());
        let (mut same, mut errs_same, mut n) = (0usize, 0usize, 0usize);
        for (x, lr, lt, model, k) in &zones {
            let (x, lr, lt) = (x.clone(), *lr, *lt);
            let comp = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
            for pol in 0..2 {
                n += 1;
                let (ra, rb) = if pol == 0 {
                    (
                        net_img.eval_zone::<Exact>(
                            &mut wa, &x, lr, lt, comp.abar, comp.zbar,
                            [0.0; 3], &mut oa,
                        ),
                        net_frz.eval_zone::<Exact>(
                            &mut wb, &x, lr, lt, comp.abar, comp.zbar,
                            [0.0; 3], &mut ob,
                        ),
                    )
                } else {
                    (
                        net_img.eval_zone::<Fast>(
                            &mut wa, &x, lr, lt, comp.abar, comp.zbar,
                            [0.0; 3], &mut oa,
                        ),
                        net_frz.eval_zone::<Fast>(
                            &mut wb, &x, lr, lt, comp.abar, comp.zbar,
                            [0.0; 3], &mut ob,
                        ),
                    )
                };
                match (ra, rb) {
                    (Ok(()), Ok(())) if bits(&oa) == bits(&ob) => same += 1,
                    (Err(ea), Err(eb)) if ea.0 == eb.0 => errs_same += 1,
                    (ra, rb) => {
                        if n - same - errs_same <= 3 {
                            println!(
                                "  differ at zone model {} k {}: {:?} / {:?}",
                                model,
                                k,
                                ra.err(),
                                rb.err()
                            );
                        }
                    }
                }
            }
        }
        let ok = same_def
            && same + errs_same == n
            && net_img.uses_image()
            && !net_frz.uses_image();
        all_ok &= ok;
        println!(
            "{net}: image in {t_img:.3} s ({}); definition equal to a fresh frozen build: {same_def}; \
             compiled with image {} / frozen {}; evaluations {n} (2 policies), bit-identical {same}, identical errors {errs_same}; weak reactions {}",
            im.check, net_img.uses_image(), net_frz.uses_image(), g.num_wk_reactions
        );
    }
    for l in store::source_log() {
        println!("log: {l}");
    }
    println!("all identical: {all_ok}");
}
