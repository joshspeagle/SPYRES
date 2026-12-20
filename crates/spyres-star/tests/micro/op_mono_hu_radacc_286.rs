// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit comparison of the `'hu'` radiative accelerations of element
//! diffusion with MESA `26.4.1` (`#286`, package P4).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_hu_radacc/
//! mesa_26_4_1_hu_radacc_reference.tsv` was written by MESA's own compiled
//! `diffusion_procs::setup_struct_info` (which calls `calc_g_rad_hu` and
//! `set1_g_rad_hu`, `star/private/diffusion_procs.f90:1042-1211, 1464-1685`)
//! and `update_rad_accel_face` (`:1687-1713`), run on the cells of
//! `star/radiative_levitation`'s starting model `sdb.mod` with its densities
//! scaled by three factors (the `srun` rows of `calls.tsv`). This test builds
//! the same face arrays, runs [`setup_struct_info`] and
//! [`update_rad_accel_face`], and compares `kmax_rad_accel`, the Fe and Ni
//! entries of `log10_g_rad`, `g_rad` and `rad_accel_face` (before and after
//! the update) face by face, and every entry of those arrays through the
//! driver's digests.
//!
//! It needs the on-demand `op_mono_op4stars` bundle and the bundled test
//! inputs (`sdb.mod`), so it is `#[ignore]` and declared in
//! `benchmarks/history_harness/known_gaps.toml`. Run it with
//! `MESA_OP_MONO_DATA_PATH=<OP4STARS_1.3/mono> cargo test --release -p
//! spyres-star --test op_mono_hu_radacc_286_test -- --ignored --nocapture`;
//! it fails when the variable is unset. It holds about 1.3 GB.

use std::path::{Path, PathBuf};

use spyres_kap::op_mono::load_op_mono_data;
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::diffusion::procs::{
    setup_struct_info, update_rad_accel_face, RadAccelHu,
};

const NC: usize = 9;
const M: usize = NC + 1;
/// Class of each species of `basic_plus_fe56_ni58` (he3 joins he4).
const CLASS_OF: [usize; 10] = [0, 1, 1, 2, 3, 4, 5, 6, 7, 8];
const CLASS_Z: [usize; NC] = [1, 2, 6, 7, 8, 10, 12, 26, 28];
const A: [f64; M] = [1.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0, 56.0, 58.0, 0.0];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_hu_radacc")
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s.trim(), 16).expect("hex field"))
}

/// The driver's digest: each double as four 16-bit chunks,
/// `poly = (poly*65599 + chunk) mod 2147483647`.
fn dig(v: &[f64], poly: &mut i64) {
    for x in v {
        let b = x.to_bits();
        for q in 0..4 {
            let c = i64::try_from((b >> (16 * q)) & 0xFFFF).unwrap();
            *poly = (*poly * 65_599 + c) % 2_147_483_647;
        }
    }
}

/// `(lnd, lnT, lnR, L, dq, conv_vel, xa(1:10))` per cell of a saved model.
fn read_model(path: &Path) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut cells = Vec::new();
    let mut in_cells = false;
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            if in_cells {
                break;
            }
            continue;
        }
        if parts[0] == "lnd" {
            in_cells = true;
            continue;
        }
        if in_cells {
            cells.push(
                parts[1..]
                    .iter()
                    .map(|p| p.replace('D', "E").parse::<f64>().unwrap())
                    .collect(),
            );
        }
    }
    cells
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (MESA_OP_MONO_DATA_PATH) and about 1.3 GB"]
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]
fn calc_g_rad_hu_matches_mesa_26_4_1_bit_for_bit() {
    let dir = std::env::var("MESA_OP_MONO_DATA_PATH").expect(
        "set MESA_OP_MONO_DATA_PATH to the OP4STARS_1.3/mono directory",
    );
    let data = load_op_mono_data(Path::new(&dir)).expect("op_dload");
    let model = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite/radiative_levitation/sdb.mod");
    let cells = read_model(&model);
    let nz = cells.len();
    let calls = std::fs::read_to_string(data_dir().join("calls.tsv")).unwrap();
    let reference = std::fs::read_to_string(
        data_dir().join("mesa_26_4_1_hu_radacc_reference.tsv"),
    )
    .unwrap();
    let ref_lines: Vec<Vec<&str>> = reference
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("rc\t"))
        .map(|l| l.split('\t').collect())
        .collect();
    let runs: Vec<(f64, f64)> = calls
        .lines()
        .filter(|l| l.starts_with("srun\t"))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (hex(f[2]), hex(f[3]))
        })
        .collect();

    let op_mono = OpMonoControls::default();
    let mut pos = 0;
    let (mut rows, mut rows_same, mut runs_same) = (0, 0, 0);
    let mut mismatches: Vec<String> = Vec::new();
    for (run, &(rf, fe)) in runs.iter().enumerate() {
        let head = &ref_lines[pos];
        pos += 1;
        assert_eq!(head[0], "srun");
        let kmax_ref: usize = head[2].parse().unwrap();
        assert_eq!(head[3].parse::<usize>().unwrap(), nz);
        let mstar = hex(head[4]);

        let t: Vec<f64> =
            cells.iter().map(|c| spyres_math::exp(c[1])).collect();
        let ln_t: Vec<f64> = cells.iter().map(|c| c[1]).collect();
        let lnd: Vec<f64> = cells.iter().map(|c| c[0]).collect();
        let rho: Vec<f64> =
            cells.iter().map(|c| spyres_math::exp(c[0]) * rf).collect();
        let mut r_face: Vec<f64> =
            cells.iter().map(|c| spyres_math::exp(c[2])).collect();
        r_face.push(0.0);
        let l_face: Vec<f64> = cells.iter().map(|c| c[3]).collect();
        let dm: Vec<f64> = cells.iter().map(|c| c[4] * mstar).collect();
        let mut alfa = vec![1.0_f64; nz];
        for k in 1..nz {
            alfa[k] = dm[k - 1] / (dm[k] + dm[k - 1]);
        }
        let mut x = vec![0.0_f64; nz * M];
        for k in 0..nz {
            for (j, &cls) in CLASS_OF.iter().enumerate() {
                x[k * M + cls] += cells[k][6 + j];
            }
            let mut xs = 0.0;
            for i in 0..NC {
                xs += x[k * M + i];
            }
            for i in 0..NC {
                x[k * M + i] /= xs;
            }
        }
        let mut class_fac = vec![Some(1.0); NC];
        class_fac[7] = Some(fe);
        let rad = RadAccelHu {
            data: &data,
            x: &x,
            a: &A,
            class_z: &CLASS_Z,
            class_fac: &class_fac,
            l_face: &l_face,
            min_t_for_radaccel: 0.0,
            min_z_for_radaccel: 26,
            max_z_for_radaccel: 28,
            screening: true,
        };
        let zeros = vec![0.0_f64; nz];
        let ones = vec![1.0_f64; nz];
        let mut rho_face = vec![0.0; nz];
        let mut t_face = vec![0.0; nz];
        let mut fpr = vec![0.0; nz];
        let mut dlnp = vec![0.0; nz];
        let mut dlnt = vec![0.0; nz];
        let mut dlnr = vec![0.0; nz];
        let mut z = vec![0.0; nz * M];
        let mut tq = vec![0.0; nz * NC];
        let mut xm_face = vec![0.0; nz];
        let mut rad_accel = vec![0.0; nz * M];
        let mut g_rad = vec![0.0; nz * NC];
        let mut lg_rad = vec![0.0; nz * NC];
        let kmax = setup_struct_info(
            0,
            nz - 1,
            NC,
            M,
            &zeros,
            &zeros,
            &zeros,
            &dm,
            &ones,
            &ones,
            &t,
            &ln_t,
            &rho,
            &lnd,
            &r_face,
            &alfa,
            &CLASS_Z,
            false,
            0,
            1.0e7,
            &op_mono,
            Some(&rad),
            &mut rho_face,
            &mut t_face,
            &mut fpr,
            &mut dlnp,
            &mut dlnt,
            &mut dlnr,
            &mut z,
            &mut tq,
            &mut xm_face,
            &mut rad_accel,
            &mut g_rad,
            &mut lg_rad,
        )
        .expect("setup_struct_info")
        .expect("faces below max_T_for_radaccel");
        assert_eq!(kmax + 1, kmax_ref, "run {}: kmax", run + 1);
        let mut upd = rad_accel.clone();
        update_rad_accel_face(0, NC, M, kmax, &lg_rad, &mut upd).unwrap();

        let nl = (kmax_ref + 1).max(2).min(nz);
        for k in 0..nl {
            let r = &ref_lines[pos];
            pos += 1;
            assert_eq!(r[0], "f");
            assert_eq!(r[1].parse::<usize>().unwrap(), k + 1);
            let want: Vec<u64> = (2..12).map(|i| hex(r[i]).to_bits()).collect();
            let got: Vec<u64> = [
                t_face[k],
                rho_face[k],
                lg_rad[k * NC + 7],
                lg_rad[k * NC + 8],
                g_rad[k * NC + 7],
                g_rad[k * NC + 8],
                rad_accel[k * M + 7],
                rad_accel[k * M + 8],
                upd[k * M + 7],
                upd[k * M + 8],
            ]
            .iter()
            .map(|v| v.to_bits())
            .collect();
            let mut poly = 0_i64;
            dig(&lg_rad[k * NC..(k + 1) * NC], &mut poly);
            dig(&g_rad[k * NC..(k + 1) * NC], &mut poly);
            dig(&rad_accel[k * M..(k + 1) * M], &mut poly);
            dig(&upd[k * M..(k + 1) * M], &mut poly);
            rows += 1;
            // Face 1 (k = 0) has no face values upstream either; its
            // T_face and rho_face are what each side's arrays start with.
            let start = usize::from(k == 0) * 2;
            if got[start..] == want[start..]
                && poly == r[12].parse::<i64>().unwrap()
            {
                rows_same += 1;
            } else if mismatches.len() < 20 {
                mismatches.push(format!(
                    "run {} face {}: SPYRES {got:016X?} digest {poly}, MESA \
                     {want:016X?} digest {}",
                    run + 1,
                    k + 1,
                    r[12]
                ));
            }
        }
        let tail = &ref_lines[pos];
        pos += 1;
        assert_eq!(tail[0], "dall");
        let mut poly = 0_i64;
        for k in 0..nz {
            dig(&lg_rad[k * NC..(k + 1) * NC], &mut poly);
            dig(&g_rad[k * NC..(k + 1) * NC], &mut poly);
            dig(&rad_accel[k * M..(k + 1) * M], &mut poly);
            dig(&upd[k * M..(k + 1) * M], &mut poly);
        }
        if poly == tail[2].parse::<i64>().unwrap() {
            runs_same += 1;
        } else {
            mismatches.push(format!(
                "run {}: whole-array digest {poly}, MESA {}",
                run + 1,
                tail[2]
            ));
        }
    }
    eprintln!(
        "setup_struct_info + update_rad_accel_face: {rows_same}/{rows} faces \
         identical; whole-array digests {runs_same}/{} identical",
        runs.len()
    );
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
