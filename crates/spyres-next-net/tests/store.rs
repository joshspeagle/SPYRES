// SPDX-License-Identifier: GPL-3.0-or-later
//! The network image against the frozen definition (#2228, set-up time).
#![allow(clippy::pedantic, clippy::float_cmp)]

use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spyres_net::{NetGeneralInfo, NetWorkState};
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_net::store::{self, StoreOptions};
use spyres_next_num::Exact;

const NET: &str = "basic.net";
/// A larger network with weaklib-table weak reactions.
const BIG: &str = "pp_and_cno_extras.net";

fn fresh_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("netstore_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn rates_dir() -> PathBuf {
    StoreOptions::from_env().rates_dir
}

fn load(dir: &Path, rates: &Path, full: bool) -> store::NetImage {
    store::load_or_build(dir, rates, NET, full).unwrap()
}

#[test]
fn an_image_equals_a_fresh_frozen_build_and_reloads_by_metadata() {
    let dir = fresh_dir("roundtrip");
    let a = load(&dir, &rates_dir(), false);
    assert_eq!(a.check, "built (missing)");
    let b = load(&dir, &rates_dir(), false);
    assert_eq!(b.check, "metadata");
    let c = load(&dir, &rates_dir(), true);
    assert_eq!(c.check, "full hash");
    let fresh = store::build_image(NET).unwrap();
    assert_eq!(store::encode_for_test(&b), store::encode_for_test(&fresh));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_payload_or_header_rebuilds() {
    let dir = fresh_dir("damage");
    let _ = load(&dir, &rates_dir(), false);
    let path = dir.join(store::file_name(NET));
    let n = fs::metadata(&path).unwrap().len();
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xEE; 8], n - 100).unwrap();
    drop(f);
    assert_eq!(
        load(&dir, &rates_dir(), false).check,
        "built (unreadable payload)"
    );
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xEE; 4], 20).unwrap();
    drop(f);
    assert_eq!(
        load(&dir, &rates_dir(), false).check,
        "built (unreadable or corrupt header)"
    );
    assert_eq!(load(&dir, &rates_dir(), false).check, "metadata");
    let _ = fs::remove_dir_all(&dir);
}

/// Copies `rates_data` so that its files can be touched and changed.
fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            copy_tree(&p, &to.join(e.file_name()));
        } else {
            fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

#[test]
fn rewritten_sources_are_rehashed_and_changed_sources_rebuild() {
    let dir = fresh_dir("sources");
    let rates = dir.join("rates_data");
    copy_tree(&rates_dir(), &rates);
    let img = dir.join("img");
    assert_eq!(load(&img, &rates, false).check, "built (missing)");
    // Same bytes in a new file: new inode and change time, same hash.
    let f = rates.join("weak_info.list");
    let bytes = fs::read(&f).unwrap();
    fs::remove_file(&f).unwrap();
    fs::write(&f, &bytes).unwrap();
    assert_eq!(load(&img, &rates, false).check, "full hash");
    // A changed file.
    let mut changed = bytes.clone();
    changed.extend_from_slice(b"\n");
    fs::write(&f, &changed).unwrap();
    assert_eq!(load(&img, &rates, false).check, "built (sources changed)");
    // A new file.
    fs::write(rates.join("extra.txt"), b"x").unwrap();
    assert_eq!(load(&img, &rates, false).check, "built (sources changed)");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_builders_leave_one_valid_image() {
    let dir = fresh_dir("builders");
    let r = rates_dir();
    let checks: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|_| s.spawn(|| load(&dir, &r, false).check))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(checks.iter().any(|c| c.starts_with("built")), "{checks:?}");
    let names: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 1, "temporary files left: {names:?}");
    assert_eq!(load(&dir, &r, true).check, "full hash");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_weak_reaction_without_its_table_is_an_explicit_error_naming_it() {
    let dir = fresh_dir("weakerr");
    let mut im = store::load_or_build(&dir, &rates_dir(), BIG, false).unwrap();
    let k = (0..im.weak.len())
        .find(|&k| im.g.weaklib_ids[k] > 0)
        .expect("a weaklib reaction");
    im.weak[k].table = Err("table removed for the test".into());
    let name = im.g.reactions[im.g.weak_reaction_num[k] - 1].name.clone();
    let mut w = NetWorkState::new(&im.g);
    let e = store::weak_rates(&im, &mut w, 2.0e7, 100.0, 0.5).unwrap_err();
    assert!(e.contains(&name) && e.contains("table removed"), "{e}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn approx21_networks_take_the_frozen_path() {
    let opts = StoreOptions {
        dir: Some(fresh_dir("a21")),
        rates_dir: rates_dir(),
        full_hash: false,
        work_dir: PathBuf::from("."),
    };
    assert!(store::image_with("approx21.net", &opts).is_none());
    assert!(store::source_log()
        .iter()
        .any(|l| l.starts_with("approx21.net: frozen path (approx21")));
}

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

fn compare(net: &str, opts: &StoreOptions) -> usize {
    let im = store::image_with(net, opts).unwrap();
    let net_img = CompiledNetwork::new(Arc::clone(&im.g)).unwrap();
    assert!(
        store::image_of(&im.g).is_some(),
        "weak rates must come from the image"
    );
    assert!(net_img.uses_image(), "{net}: compiled without its image");
    let frozen = Arc::new(NetGeneralInfo::from_name(net).unwrap());
    assert!(store::image_of(&frozen).is_none());
    let net_frz = CompiledNetwork::new(frozen).unwrap();
    assert!(!net_frz.uses_image());
    let ns = net_img.n_species();
    let (mut wa, mut wb) = (net_img.workspace(), net_frz.workspace());
    let (mut oa, mut ob) = (ZoneNet::default(), ZoneNet::default());
    let mut x = vec![1e-4; ns];
    x[0] = 0.6;
    if ns > 3 {
        x[3] = 0.3;
    }
    let mut n = 0;
    for i in 0..60 {
        let ln_t = (6.5 + 0.05 * f64::from(i)) * std::f64::consts::LN_10;
        for j in 0..12 {
            let ln_rho = (-2.0 + 0.6 * f64::from(j)) * std::f64::consts::LN_10;
            let ra = net_img.eval_zone::<Exact>(
                &mut wa, &x, ln_rho, ln_t, 1.3, 1.1, [0.0; 3], &mut oa,
            );
            let rb = net_frz.eval_zone::<Exact>(
                &mut wb, &x, ln_rho, ln_t, 1.3, 1.1, [0.0; 3], &mut ob,
            );
            match (&ra, &rb) {
                (Ok(()), Ok(())) => {
                    assert_eq!(
                        bits(&oa),
                        bits(&ob),
                        "{net} at ln T {ln_t}, ln rho {ln_rho}"
                    );
                    n += 1;
                }
                (Err(a), Err(b)) => assert_eq!(a.0, b.0),
                _ => panic!("{net}: {ra:?} against {rb:?}"),
            }
        }
    }
    n
}

#[test]
fn network_outputs_from_the_image_equal_the_frozen_definition_bit_for_bit() {
    let opts = StoreOptions {
        dir: Some(fresh_dir("outputs")),
        rates_dir: rates_dir(),
        full_hash: false,
        work_dir: PathBuf::from("."),
    };
    // log T 6.5 to 9.45 crosses the weaklib blend windows.
    for net in [NET, BIG] {
        assert!(compare(net, &opts) > 600, "{net}");
    }
}

/// A third bundled network the prototype compiles, with weaklib tables.
const BIGGER: &str = "pp_cno_extras_o18_ne22.net";

fn opts(name: &str) -> StoreOptions {
    StoreOptions {
        dir: Some(fresh_dir(name)),
        rates_dir: rates_dir(),
        full_hash: false,
        work_dir: PathBuf::from("."),
    }
}

#[test]
fn a_reloaded_image_equals_a_fresh_frozen_object_field_by_field() {
    let o = opts("fields");
    let dir = o.dir.clone().unwrap();
    for net in [NET, BIG, BIGGER] {
        let built =
            store::load_or_build(&dir, &o.rates_dir, net, false).unwrap();
        assert_eq!(built.check, "built (missing)", "{net}");
        let loaded =
            store::load_or_build(&dir, &o.rates_dir, net, false).unwrap();
        assert_eq!(loaded.check, "metadata", "{net}");
        let frozen = NetGeneralInfo::from_name(net).unwrap();
        let diffs = store::definition_diffs(&loaded.g, &frozen);
        assert!(diffs.is_empty(), "{net}: fields differ: {diffs:?}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn local_net_files_and_rate_lists_in_the_work_dir_take_the_frozen_path() {
    let work = fresh_dir("work");
    let mut o = opts("override");
    o.work_dir = work.clone();
    assert!(store::work_dir_override(&work, NET).is_none());
    assert!(store::work_dir_override(&work, "nets/basic.net").is_some());
    assert!(store::work_dir_override(&work, "my_own.net").is_some());
    fs::write(work.join("inlist"), "unrelated").unwrap();
    // A case's own README.rst shares its name with the network folder's.
    fs::write(work.join("README.rst"), "unrelated").unwrap();
    assert!(store::work_dir_override(&work, NET).is_none());
    for f in ["reactions.list", "skip_warnings.list", "basic.net"] {
        fs::write(work.join(f), "").unwrap();
        let why = store::work_dir_override(&work, BIG).expect(f);
        assert!(why.contains(f), "{why}");
        fs::remove_file(work.join(f)).unwrap();
    }
    // An include of BIG, in `nets/`.
    fs::create_dir_all(work.join("nets")).unwrap();
    fs::write(work.join("nets").join("pp_extras.net"), "").unwrap();
    assert!(store::image_with(BIG, &o).is_none());
    assert!(store::source_log()
        .iter()
        .any(|l| l.starts_with(BIG)
            && l.contains("frozen path (local network file")));
    let _ = fs::remove_dir_all(&work);
    let _ = fs::remove_dir_all(o.dir.unwrap());
}

/// `store::weak_rates` (the image's pass 1) against the frozen
/// `get_weaklib_rates` (`spyres-net` `weak_eval.rs:382-497`, pass 1 at
/// `:409-446`, `eval_weak_blended_no_special_ierr` at `:66-167`,
/// `weak_low_t_rate` at `:318-369`) on a grid of `T`, `rho`, `Ye` and `eta`
/// inside, on the edges of and outside the weak tables (`T9` 0.01 to 100,
/// `log10(Ye rho)` 1 to 11), through the low-`T` branch, and at zero and
/// non-finite inputs: the same bits on every output, or the same error.
/// `eta` enters only the special-rate pass, which networks with an image
/// do not have; `weak_rate_factor` is 1 and Suzuki tables are off, as the
/// lab caller passes them.
#[test]
fn image_weak_rates_equal_the_frozen_function_on_a_grid() {
    let o = opts("weakgrid");
    let mut log_ts: Vec<f64> =
        (0..=130).map(|i| 4.5 + 0.05 * f64::from(i)).collect();
    log_ts.extend([7.0, 11.0, 7.0 - 1e-12, 11.0 + 1e-12]);
    let mut log_rhos: Vec<f64> =
        (0..=84).map(|i| -8.0 + 0.25 * f64::from(i)).collect();
    log_rhos.extend([1.0 - 0.301_029_995_663_981_2, 11.301_029_995_663_981]);
    let yes = [0.0, 0.3, 0.5, 0.86, 1.0];
    let etas = [-10.0, 0.0, 25.0];
    let specials = [0.0, f64::NAN, f64::INFINITY, -1.0];
    for net in [NET, BIG, BIGGER] {
        let im = store::image_with(net, &o).unwrap();
        let frozen = NetGeneralInfo::from_name(net).unwrap();
        let (mut wa, mut wb) =
            (NetWorkState::new(&im.g), NetWorkState::new(&frozen));
        let (mut same, mut errs, mut seen_err) = (0usize, 0usize, Vec::new());
        let mut check = |t: f64, rho: f64, ye: f64, eta: f64| {
            let ra = store::weak_rates(&im, &mut wa, t, rho, ye);
            let rb = spyres_net::weak_eval::get_weaklib_rates(
                &frozen,
                &mut wb,
                t,
                t.log10(),
                rho,
                rho.log10(),
                ye,
                1.3,
                1.1,
                1.2,
                eta,
                0.0,
                0.0,
                1.0,
                false,
            )
            .map_err(|e| e.to_string());
            match (&ra, &rb) {
                (Ok(()), Ok(())) => {
                    let k = frozen.num_wk_reactions;
                    for (a, b) in [
                        (&wa.wk_lambda, &wb.wk_lambda),
                        (&wa.wk_dlambda_dln_t, &wb.wk_dlambda_dln_t),
                        (&wa.wk_dlambda_dln_rho, &wb.wk_dlambda_dln_rho),
                        (&wa.wk_q, &wb.wk_q),
                        (&wa.wk_qneu, &wb.wk_qneu),
                        (&wa.wk_dqneu_dln_t, &wb.wk_dqneu_dln_t),
                        (&wa.wk_dqneu_dln_rho, &wb.wk_dqneu_dln_rho),
                    ] {
                        let ab: Vec<u64> =
                            a[..k].iter().map(|x| x.to_bits()).collect();
                        let bb: Vec<u64> =
                            b[..k].iter().map(|x| x.to_bits()).collect();
                        assert_eq!(
                            ab, bb,
                            "{net} T {t} rho {rho} Ye {ye} eta {eta}"
                        );
                    }
                    same += 1;
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a, b, "{net} T {t} rho {rho} Ye {ye}");
                    if !seen_err.contains(a) {
                        seen_err.push(a.clone());
                    }
                    errs += 1;
                }
                _ => panic!(
                    "{net} T {t} rho {rho} Ye {ye}: {ra:?} against {rb:?}"
                ),
            }
        };
        for &lt in &log_ts {
            for &lr in &log_rhos {
                for &ye in &yes {
                    for &eta in &etas {
                        check(10f64.powf(lt), 10f64.powf(lr), ye, eta);
                    }
                }
            }
        }
        for &s in &specials {
            for &ye in &yes {
                check(s, 1e5, ye, 0.0);
                check(1e8, s, ye, 0.0);
                check(1e8, 1e5, s, 0.0);
            }
        }
        println!(
            "{net}: weak reactions {} (weaklib {}), identical outputs {same}, identical errors {errs}: {seen_err:?}",
            frozen.num_wk_reactions,
            frozen.weaklib_ids.iter().filter(|&&i| i > 0).count()
        );
        assert!(same > 100_000, "{net}");
    }
    let _ = fs::remove_dir_all(o.dir.unwrap());
}
