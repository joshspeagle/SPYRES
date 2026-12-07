// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` ADIPLS `gensr` oracle runs
//! (`benchmarks/fortran_mesa/adipls_gensr_oracles/`, driver linked against
//! MESA's compiled `libadipls.a`; `#1301`, `#171`) for `derive`, `deriv2`,
//! `leq`, `aramax`, `vinta`, `danorm`, `lir`, `derivk`, `vintk` and
//! `lininh4`, `lininh` (both directions), `gravpo` and `testri`.

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use spyres_adipls::gensr_derive::derive_faithful;
use spyres_adipls::gm1ker;
use spyres_adipls::{
    adirhs, delta1, parse_adipls_pruned_in, rhskdbh, rhskdbsph, Cincnt, Csexpc,
    RotDat,
};
use spyres_adipls::{
    aramax, danorm, deriv2, derive, derivk, leq, lininh4, lir, vinta, vintk,
    DerivkCache, LirState, VintkCache, XlmultCache,
};
use spyres_adipls::{bckdbh, bckdbsph, sph, uhx};
use spyres_adipls::{
    cont_ccore, cont_rcore, rescale_mesh, resdsc, resexp, rseta4, stcvzb,
    test_mono, testcg, tstaml,
};
use spyres_adipls::{delta2, delta3};
use spyres_adipls::{
    eiginh, gravpo, iclcon, ieigst, lininh, rnmean, sclasl, testri, varfrq,
    xlmult, AmdlAa, Cprcns, RhsDat, Varcon, VarfrqCache,
};
use spyres_adipls::{nrk, nrkm, NrkDims, NrkmBcOut, NrkmDims, NrkmState};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/adipls_gensr_oracles/mesa_26_4_1_adipls_gensr.hex"
));

/// Oracle records `REC <name> <n> <hex>...` in file order (a name may
/// repeat), with the names read so far, so a test can assert that every
/// record the driver emitted was consumed.
struct Rec {
    map: HashMap<String, Vec<Vec<u64>>>,
    used: RefCell<HashSet<String>>,
}

impl std::ops::Index<&str> for Rec {
    type Output = Vec<Vec<u64>>;
    fn index(&self, name: &str) -> &Self::Output {
        self.used.borrow_mut().insert(name.to_string());
        &self.map[name]
    }
}

impl std::ops::Index<&String> for Rec {
    type Output = Vec<Vec<u64>>;
    fn index(&self, name: &String) -> &Self::Output {
        &self[name.as_str()]
    }
}

fn records() -> Rec {
    let mut map: HashMap<String, Vec<Vec<u64>>> = HashMap::new();
    for line in ORACLE_HEX.lines().filter(|l| l.starts_with("REC ")) {
        let mut it = line.split_whitespace().skip(1);
        let name = it.next().expect("name").to_string();
        let n: usize = it.next().expect("count").parse().expect("count");
        let vals: Vec<u64> = it
            .map(|w| u64::from_str_radix(w, 16).expect("hex bits"))
            .collect();
        assert_eq!(vals.len(), n, "{name}");
        map.entry(name).or_default().push(vals);
    }
    Rec {
        map,
        used: RefCell::new(HashSet::new()),
    }
}

fn bits(rec: &Rec, name: &str) -> Vec<u64> {
    rec[name][0].clone()
}

fn fv(rec: &Rec, name: &str) -> Vec<f64> {
    bits(rec, name).iter().map(|b| f64::from_bits(*b)).collect()
}

fn same(label: &str, got: &[f64], want: &[u64]) {
    assert_eq!(got.len(), want.len(), "{label}: row length");
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), *w, "{label}[{n}]");
    }
}

fn int_of(rec: &Rec, name: &str, k: usize) -> i64 {
    f64::from_bits(rec[name][k][0]) as i64
}

fn derive_and_deriv2_match_mesa_libadipls_bit_for_bit(rec: &Rec) {
    let x = fv(rec, "DV_X");
    let y = fv(rec, "DV_Y");
    let mut d = vec![0.0_f64; 12];
    let mut e = vec![0.0_f64; 12];
    derive(&x, &y, &mut d, 12, 1, 1, 1, 1);
    deriv2(&x, &y, &mut e, 12, 1, 1, 1, 1);
    same("derive", &d, &rec["DV_D1"][0]);
    same("deriv2", &e, &rec["DV_D2"][0]);
    let mut d1 = vec![0.0_f64; 12];
    let mut d2 = vec![0.0_f64; 12];
    derive_faithful(&x, &y, &mut d1, 12, 1, 1, 1, 1, false).unwrap();
    derive_faithful(&x, &y, &mut d2, 12, 1, 1, 1, 1, true).unwrap();
    same("derive_faithful", &d1, &rec["DV_D1"][0]);
    same("deriv2 faithful", &d2, &rec["DV_D2"][0]);
}

fn leq_aramax_vinta_danorm_lir_match_mesa_libadipls_bit_for_bit(rec: &Rec) {
    let mut a = fv(rec, "LEQ_A");
    let mut b = fv(rec, "LEQ_B");
    let det = leq(&mut a, &mut b, 5, 2, 6, 5);
    same("leq a", &a, &rec["LEQ_A_OUT"][0]);
    same("leq b", &b, &rec["LEQ_B_OUT"][0]);
    same("leq det", &[det], &rec["LEQ_DET"][0]);
    let (xe, ae, d2) = aramax(&fv(rec, "AR_X"), &fv(rec, "AR_A"), 1, 12);
    same("aramax xe", &[xe], &rec["AR_XE"][0]);
    same("aramax ae", &[ae], &rec["AR_AE"][0]);
    same("aramax d2", &[d2], &rec["AR_D2"][0]);
    let x = fv(rec, "VA_X");
    let f = fv(rec, "VA_F");
    let mut y = vec![0.0_f64; 40];
    vinta(&x, &f, &mut y, 9, 1, 1);
    same("vinta 9", &y, &rec["VA_Y9"][0]);
    let mut y = vec![0.0_f64; 40];
    vinta(&x, &f, &mut y, 10, 2, 2);
    same("vinta 10", &y, &rec["VA_Y10"][0]);
    same("danorm", &[danorm(&f, 7, 1.0e-30)], &rec["DN_R"][0]);
    let zi = fv(rec, "LI_Z");
    let yi = fv(rec, "LI_Y");
    let mut st = LirState::default();
    for ic in 0..6 {
        let z = 0.05_f64 + 0.27_f64 * f64::from(u8::try_from(ic).unwrap());
        let mut yo = [0.0_f64; 2];
        let inter = lir(z, &zi, &mut yo, &yi, 2, 2, 8, 1, &mut st);
        same(&format!("lir {ic}"), &yo, &rec["LI_O"][ic]);
        assert_eq!(i64::from(inter), int_of(rec, "LI_I", ic), "lir inter {ic}");
    }
}

fn derivk_and_vintk_match_mesa_libadipls_bit_for_bit(rec: &Rec) {
    let x = fv(rec, "DK_X");
    let mut y = fv(rec, "DK_Y");
    let mut dy = vec![0.0_f64; 24];
    let mut dc = DerivkCache::default();
    let ii = derivk(&x, &y, &mut dy, 2, 10, 2, 2, 2, &mut dc).unwrap();
    assert_eq!(i64::try_from(ii).unwrap(), int_of(rec, "DK_II", 0));
    same("derivk", &dy[..20], &rec["DK_D"][0]);
    for v in &mut y {
        *v = *v * 1.5_f64 + 0.2_f64;
    }
    derivk(&x, &y, &mut dy, 2, 10, 2, 2, 0, &mut dc).unwrap();
    same("derivk reuse", &dy[..20], &rec["DK_D2"][0]);
    let mut yv = vec![0.0_f64; 24];
    yv[0] = 0.25_f64;
    yv[1] = -0.5_f64;
    let mut vc = VintkCache::default();
    let ii = vintk(&x, &y, &mut yv, 2, 10, 2, 2, 3, &mut vc);
    assert_eq!(i64::try_from(ii).unwrap(), int_of(rec, "VK_II", 0));
    same("vintk", &yv[..20], &rec["VK_Y"][0]);
    vintk(&x, &y, &mut yv, 2, 10, 2, 2, 0, &mut vc);
    same("vintk reuse", &yv[..20], &rec["VK_Y2"][0]);
}

fn lininh4_matches_mesa_libadipls_bit_for_bit(rec: &Rec) {
    let x = fv(rec, "LH_X");
    let mut y = vec![0.0_f64; 32];
    y[0] = 1.0;
    y[1] = 0.5;
    y[2] = -0.25;
    y[3] = 0.75;
    lininh4(
        &x,
        &mut y,
        4,
        2,
        2,
        1,
        1,
        8,
        0,
        0,
        |xx: f64, fd: &mut [[f64; 4]; 4], _finh: &mut [f64; 8], nd: usize| {
            fd[0][0] = 2.0_f64 + xx * (0.9_f64 - xx * 0.35_f64);
            fd[0][1] = 0.3_f64 * (1.0_f64 - 0.5_f64 * xx * xx);
            fd[1][0] = -0.4_f64 * xx;
            fd[1][1] = -1.5_f64 + 0.2_f64 * xx + 0.01_f64 * nd as f64;
            Ok(())
        },
    )
    .unwrap();
    same("lininh4", &y, &rec["LH_Y"][0]);
}

fn rhsdr2(xx: f64, fd: &mut [f64], finh: &mut [f64], ifd: usize, nd: usize) {
    fd[0] = 2.0_f64 + xx * (0.9_f64 - xx * 0.35_f64);
    fd[ifd] = 0.3_f64 * (1.0_f64 - 0.5_f64 * xx * xx);
    fd[1] = -0.4_f64 * xx;
    fd[ifd + 1] = -1.5_f64 + 0.2_f64 * xx + 0.01_f64 * nd as f64;
    finh[0] = 0.2_f64 + 0.1_f64 * xx;
    finh[1] = -0.3_f64 * xx;
    finh[2] = 0.05_f64;
    finh[3] = 0.15_f64 * xx + 0.01_f64 * nd as f64;
}

fn lininh_matches_mesa_libadipls_forward_and_inward(rec: &Rec) {
    let x = fv(rec, "LH_X");
    let init = [1.0_f64, 0.5, -0.25, 0.75];
    let mut r21 = 0.0_f64;
    // Forward from x(1), isn = 1.
    let mut y = vec![0.0_f64; 32];
    y[..4].copy_from_slice(&init);
    lininh(&x, 0, &mut y, 0, rhsdr2, 2, 4, 2, 1, 1, 8, &mut r21, 0).unwrap();
    same("lininh forward", &y, &rec["LI_FY"][0]);
    // Inward from x(5), isn = -1: upstream passes `x(5), y(1,5)` and steps
    // to x(1) (`shtint.c.d.f:125`, `:140`).
    let mut y = vec![0.0_f64; 32];
    y[16..20].copy_from_slice(&init);
    lininh(&x, 4, &mut y, 4, rhsdr2, 2, 4, 2, -1, 5, 5, &mut r21, 0).unwrap();
    same("lininh inward", &y, &rec["LI_BY"][0]);
}

fn gravpo_matches_mesa_libadipls_on_thinned_and_unthinned_meshes(rec: &Rec) {
    let y = fv(rec, "GP_Y");
    let aa = fv(rec, "GP_AA");
    let (el, eprufl) = (2.0_f64, 1.0e-30_f64);
    let ell = el * (el + 1.0_f64);
    let mut cases = 0;
    // `GP_X` starts at x(1) = 0 (`nc = 2`); `GP_X2` at x(1) > 0 (`nc = 1`).
    for (tag, xname, nn, iasn, d7) in [
        ("GP1", "GP_X", 9, 1, 1.0_f64),
        ("GP2", "GP_X", 9, 2, 1.0),
        ("GP3", "GP_X", 10, 2, -1.0),
        ("GP4", "GP_X", 9, 2, -1.0),
        ("GP5", "GP_X2", 9, 1, 1.0),
        ("GP6", "GP_X2", 10, 2, -1.0),
    ] {
        let x = fv(rec, xname);
        let mut data = [0.0_f64; 8];
        data[6] = d7;
        let mut yp = vec![0.0_f64; 2 * 10];
        let mut xc = XlmultCache::default();
        let out = gravpo(
            &x, &y, &data, &aa, 2, 10, nn, iasn, &mut yp, 2, el, ell, ell,
            eprufl, &mut xc,
        );
        // On `icry = -1` the driver's `yp` and `dsig` keep their zero
        // initial values, which is what upstream leaves too.
        let got: Vec<f64> = (0..10)
            .map(|n| yp[2 * n])
            .chain(std::iter::once(out.dsig))
            .collect();
        same(tag, &got, &rec[&format!("{tag}_YP")][0]);
        assert_eq!(
            i64::from(out.icry),
            int_of(rec, &format!("{tag}_ICRY"), 0),
            "{tag}: icry"
        );
        cases += 1;
    }
    assert_eq!(cases, 6);
}

fn testri_matches_mesa_libadipls_for_reject_and_accept_branches(rec: &Rec) {
    let y = fv(rec, "TR_Y");
    let yri = fv(rec, "TR_YRI");
    let aa = fv(rec, "GP_AA");
    // `TR_X` starts at x(1) > 0 (`nc = 1`), `TR_X0` at x(1) = 0 (`nc = 2`);
    // `dsgrcp = 0` rejects, `dsgrcp = 0.1` accepts (adipls.c.d.f:2309-2311).
    for (tag, xname, iasn, el, dsgrcp) in [
        ("TR1", "TR_X", 1, 2.0_f64, 0.0_f64),
        ("TR2", "TR_X", 2, 2.0, 0.0),
        ("TR3", "TR_X", 1, 0.0, 0.0),
        ("TR4", "TR_X", 1, 2.0, 0.1),
        ("TR5", "TR_X", 2, 0.0, 0.1),
        ("TR6", "TR_X0", 1, 2.0, 0.0),
        ("TR7", "TR_X0", 1, 2.0, 0.1),
        ("TR8", "TR_X0", 2, 0.0, 0.1),
    ] {
        let x = fv(rec, xname);
        let out = testri(
            &x, &y, &yri, 2, 2, 10, iasn, &aa, 10, el, 0.5, 0.51, dsgrcp,
        );
        let want = &rec[tag][0];
        assert_eq!(out.dsolrc.to_bits(), want[0], "{tag}: dsolrc");
        assert_eq!(
            f64::from(out.isigcv),
            f64::from_bits(want[1]),
            "{tag}: isigcv"
        );
        assert_eq!(
            f64::from(out.istatus),
            f64::from_bits(want[2]),
            "{tag}: istatus"
        );
    }
}

fn rhsdr3(xx: f64, fd: &mut [f64], _finh: &mut [f64], ifd: usize, nd: usize) {
    fd[0] = 0.3_f64 + 0.2_f64 * xx;
    fd[ifd] = 1.1_f64 - 0.3_f64 * xx * xx;
    fd[1] = -1.4_f64 + 0.5_f64 * xx + 0.01_f64 * nd as f64;
    fd[ifd + 1] = -0.2_f64 * xx;
}

fn eiginh_matches_mesa_libadipls_forward_and_inward(rec: &Rec) {
    let x = fv(rec, "LH_X");
    // Forward from x(1), isn = 1.
    let mut y = vec![0.0_f64; 32];
    y[0] = 1.0;
    y[1] = 0.5;
    let icls = eiginh(&x, 0, &mut y, 0, rhsdr3, 2, 4, 1, 1, 1, 8).unwrap();
    same("eiginh forward", &y, &rec["EI_FY"][0]);
    assert_eq!(i64::from(icls), int_of(rec, "EI_FC", 0), "forward icls");
    // Inward from x(5), isn = -1, as `shtint.c.d.f:140` calls it.
    let mut y = vec![0.0_f64; 32];
    y[16] = 1.0;
    y[17] = 0.5;
    let icls = eiginh(&x, 4, &mut y, 4, rhsdr3, 2, 4, 1, -1, 5, 5).unwrap();
    same("eiginh inward", &y, &rec["EI_BY"][0]);
    assert_eq!(i64::from(icls), int_of(rec, "EI_BC", 0), "inward icls");
}

/// Calls that reach glibc `exp`, `log`, `pow`, `sin`, `cos` and `atan2`
/// through Fortran intrinsics (`rnmean.d.f:26`, `xlmult.d.f:101-109`,
/// `sclasl.c.d.f:38`, `eiginh.d.f:155-188`, `:298-327`). The driver inputs
/// are values where the crlibm and glibc results differ.
fn intrinsic_calls_match_mesa_libadipls(rec: &Rec) {
    // rnmean: Gaussian weights `exp(-3 xx**2)`; imean 65 and 77 differ.
    let a = fv(rec, "RN_A");
    for (k, imean0) in [65, 77, 31, 101].into_iter().enumerate() {
        let mut imean = imean0;
        let mut b = vec![0.0_f64; 60];
        rnmean(&a, &mut b, 60, 1, 1, &mut imean);
        assert_eq!(i64::from(imean), int_of(rec, "RN_I", k), "rnmean {k}");
        same(&format!("rnmean {k}"), &b, &rec["RN_B"][k]);
    }
    // xlmult: `log(ax)`, `log(ay)`, `exp(xml)` (icxm = 1) and `ax**el`.
    for (name, icxm) in [("XL1", 1), ("XL0", 0)] {
        let n = rec.map[&format!("{name}_IN")].len();
        assert_eq!(n, rec.map[name].len());
        for k in 0..n {
            let q = &rec[&format!("{name}_IN")][k];
            let q: Vec<f64> = q.iter().map(|b| f64::from_bits(*b)).collect();
            let mut cache = XlmultCache::default();
            let (v, ierr) = xlmult(q[0], q[1], q[2], icxm, &mut cache);
            let want = &rec[name][k];
            assert_eq!(v.to_bits(), want[0], "{name} {k}");
            assert_eq!(f64::from(ierr).to_bits(), want[1], "{name} ierr {k}");
        }
    }
    // sclasl, plane case: `exp(el * (x(n) - x(nev1)))`.
    for k in 0..rec.map["SC_P"].len() {
        let el = fv_k(rec, "SC_P_IN", k)[0];
        let xs2 = fv_k(rec, "SC_P_X", k);
        let mut y = [1.1_f64, -0.6, 0.4, 0.9];
        let mut cache = XlmultCache::default();
        sclasl(&xs2, &mut y, 2, 2, 2, 2, 1, el, 1, &mut cache);
        same(&format!("sclasl plane {k}"), &y, &rec["SC_P"][k]);
    }
    // iclcon called directly: `atan2` (ie < 1) and `log` (ie > 1) branches
    // on inputs where glibc and crlibm give different zero counts.
    for k in 0..rec.map["ICL"].len() {
        let q = fv_k(rec, "ICL_IN", k);
        let a = [q[0], q[1], q[2], q[3]];
        let al = [q[5], q[6]];
        let cc = [q[7], 0.0, q[8], 0.0];
        let got = iclcon(0.0, &a, q[4], &al, &cc, q[9] as i32);
        assert_eq!(f64::from(got).to_bits(), rec["ICL"][k][0], "iclcon {k}");
    }
    // ieigst and iclcon: oscillatory, degenerate and two real roots.
    let mut k = 0;
    for (im, ncase) in [3_usize, 3, 9].into_iter().enumerate() {
        let am: [f64; 4] = fv_k(rec, "EG_A", im).try_into().unwrap();
        let tv = fv_k(rec, "EG_T", im);
        for _ in 0..ncase {
            let y0 = fv_k(rec, "EG_Y0", k);
            let mut yo = Vec::new();
            let (mut ies, mut icls) = (Vec::new(), Vec::new());
            for t in &tv {
                let mut yy = [y0[0], y0[1]];
                let mut al = [0.0_f64; 2];
                let mut cc = [0.0_f64; 8];
                let ie = ieigst(&am, &mut yy, *t, 1, &mut al, &mut cc);
                icls.push(f64::from(iclcon(0.0, &am, *t, &al, &cc, ie)));
                ies.push(f64::from(ie));
                yo.extend_from_slice(&yy);
            }
            let io: Vec<f64> = ies.into_iter().chain(icls).collect();
            same(&format!("ieigst {im} {k}"), &yo, &rec["EG_Y"][k]);
            same(&format!("ie, iclcon {im} {k}"), &io, &rec["EG_I"][k]);
            k += 1;
        }
    }
    assert_eq!(k, rec.map["EG_Y"].len());
}

fn fv_k(rec: &Rec, name: &str, k: usize) -> Vec<f64> {
    rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
}

/// `varfrq` (`varfrq.n.d.f:101`, `:139`, `:203`): `epsufl**(1/(1+el))`,
/// `xx**el` and `xx**(-1-el)` through glibc `pow`.
fn varfrq_matches_mesa_libadipls(rec: &Rec) {
    const NV: usize = 60;
    let data: [f64; 8] = fv(rec, "VF_D").try_into().unwrap();
    let cprcns = Cprcns::default();
    let mut cache = VarfrqCache::default();
    for k in 0..rec.map["VF_S"].len() {
        let x = fv_k(rec, "VF_X", k);
        let y = fv_k(rec, "VF_Y", k);
        let av = fv_k(rec, "VF_AA", k);
        let mut aa = AmdlAa::new_unset(NV);
        for row in [1_usize, 2, 3, 4, 5, 10] {
            let vals: Vec<f64> =
                (0..NV).map(|n| av[n * 10 + row - 1]).collect();
            aa.set_row(row, vals).unwrap();
        }
        let inp = fv_k(rec, "VF_IN", k);
        let el = inp[0];
        let mut varcon = Varcon {
            ivarf: inp[1] as i32,
            npvarf: 0,
            kvarfc: 2,
        };
        let ell = el * (el + 1.0);
        let rhs = RhsDat {
            el,
            ell,
            alb: 1.0,
            els: ell.sqrt(),
            el1: el - 1.0,
            sig: 2.5,
            anres: 0.0,
            perfac: 0.0,
            data,
        };
        let sigv = varfrq(
            &x,
            &y,
            &data,
            &aa,
            2.5,
            3,
            NV,
            1,
            &rhs,
            &cprcns,
            &mut varcon,
            &mut cache,
        )
        .unwrap();
        let want = &rec["VF_S"][k];
        assert_eq!(sigv.to_bits(), want[0], "varfrq {k}");
        // `ivarf` is reset from 3 to 1 for non-radial modes.
        assert_eq!(f64::from(varcon.ivarf).to_bits(), want[1], "ivarf {k}");
    }
}

/// `rhskdbh` (`uhx.d.f:116`, `q**2.`), `rhskdbsph` (`sph.d.f:202`,
/// `freq**2.`) and `delta1` (`delta1.d.f:65,76-77,84,86`): real-constant
/// squares are `pow` calls in the reference object, which differ from
/// `x * x` on the inputs chosen here.
fn rotation_matches_mesa_libadipls(rec: &Rec) {
    const NN: usize = 12;
    let mut cs = [0.0_f64; 50];
    cs[1] = 1.989e33;
    cs[2] = 6.96e10;
    cs[19] = 2.2;
    for k in 0..rec.map["RH"].len() {
        let q = fv_k(rec, "RH_IN", k);
        let mut aq = [0.0_f64; 10];
        aq[..5].copy_from_slice(&q[3..8]);
        let (mut f, mut fd) = ([0.0_f64; 2], [0.0_f64; 4]);
        rhskdbh(&cs, q[0], &q[1..3], &aq, &mut f, &mut fd, 2, 1);
        let got: Vec<f64> = f.iter().chain(&fd).copied().collect();
        same(&format!("rhskdbh {k}"), &got, &rec["RH"][k]);
    }
    for k in 0..rec.map["SP"].len() {
        let q = fv_k(rec, "SP_IN", k);
        let (mut f, mut fd) = ([0.0_f64; 2], [0.0_f64; 6]);
        rhskdbsph(q[0], &q[1..3], &q[3..4], &q[4..24], &mut f, &mut fd, 2, 1);
        let got: Vec<f64> = f.iter().chain(&fd).copied().collect();
        same(&format!("rhskdbsph {k}"), &got, &rec["SP"][k]);
    }
    for k in 0..rec.map["D1"].len() {
        let el = fv_k(rec, "D1_IN", k)[0];
        let x: Vec<f64> = (0..NN).map(|n| n as f64 / (NN - 1) as f64).collect();
        let (d1, d1as) = delta1(
            &cs,
            &x,
            &fv_k(rec, "D1_Y", k),
            &fv_k(rec, "D1_A", k),
            &fv_k(rec, "D1_O", k),
            2,
            10,
            NN,
            el,
        );
        same(&format!("delta1 {k}"), &d1, &rec["D1"][k]);
        same(&format!("delta1as {k}"), &d1as, &rec["D1AS"][k]);
    }
}

/// `adirhs` with `anres != 0`: the inhomogeneous terms carry `t**anres`, a
/// glibc `pow` call (`adirhs.c.d.f:150`), at points where it differs from
/// crlibm.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn adirhs_matches_mesa_libadipls(rec: &Rec) {
    const NN: usize = 12;
    let aa_flat = fv(rec, "RA_AA");
    let mut aa = AmdlAa::new_unset(NN);
    for row in 1..=10 {
        let vals: Vec<f64> =
            (0..NN).map(|n| aa_flat[n * 10 + row - 1]).collect();
        aa.set_row(row, vals).unwrap();
    }
    let input =
        parse_adipls_pruned_in(crate::core_171::BASE_PRUNED_IN).unwrap();
    let mut cincnt = Cincnt::from_input(&input);
    cincnt.icow = 0;
    cincnt.iturpr = 0;
    cincnt.iplneq = 0;
    cincnt.iriche = 0;
    let csexpc = Csexpc {
        yt41: 0.7,
        yt43: -0.4,
        ..Csexpc::default()
    };
    for k in 0..rec.map["RA"].len() {
        let q = fv_k(rec, "RA_IN", k);
        let el = q[2];
        let ell = el * (el + 1.0);
        let rhs = RhsDat {
            el,
            ell,
            alb: 0.6,
            els: ell.sqrt(),
            el1: el - 1.0,
            sig: 2.5,
            anres: q[3],
            perfac: 0.0,
            data: [0.0; 8],
        };
        let mut fd = [[0.0_f64; 4]; 4];
        let mut finh = [0.0_f64; 8];
        adirhs(
            q[0],
            &mut fd,
            &mut finh,
            q[1] as usize,
            &aa,
            &rhs,
            &RotDat::default(),
            &cincnt,
            &csexpc,
        )
        .unwrap();
        let mut got = Vec::new();
        for j in 0..4 {
            for row in &fd {
                got.push(row[j]);
            }
        }
        got.extend_from_slice(&finh);
        same(&format!("adirhs {k}"), &got, &rec["RA"][k]);
    }
}

/// `rseta4` (`iresa4 = 10`) and `resdsc` (both `ndisc` branches): each model
/// is searched so that exactly one `log` site gives a glibc value that differs
/// from crlibm. Model order: one per log site (A, then B1-B4, then C1-C4; B and C name
/// the `ndisc > 0` and `ndisc = 0` branches).
fn srdist_logs_match_mesa_libadipls(rec: &Rec) {
    let from = |v: &[u64]| -> Vec<f64> {
        v.iter().map(|b| f64::from_bits(*b)).collect()
    };
    let tags = ["A", "B", "B", "B", "B", "C", "C", "C", "C"];
    let (mut ia, mut ib, mut ic) = (0_usize, 0_usize, 0_usize);
    for (k, tag) in tags.iter().enumerate() {
        let x = from(&rec["SD_X"][k]);
        let mut aa = from(&rec["SD_AA"][k]);
        match *tag {
            "A" => {
                let mut data = [0.0_f64; 8];
                rseta4(&x, &mut aa, 12, &mut data, 5, 10).unwrap();
                same(&format!("rseta4 {ia}"), &aa, &rec["SD_OA"][ia]);
                ia += 1;
            }
            "B" => {
                resdsc(&x, &mut aa, 12, &[6, 7], 1, 5, 1);
                same(&format!("resdsc ndisc>0 {ib}"), &aa, &rec["SD_OD1"][ib]);
                ib += 1;
            }
            _ => {
                resdsc(&x, &mut aa, 12, &[6, 7], 1, 5, 0);
                same(&format!("resdsc ndisc=0 {ic}"), &aa, &rec["SD_OD0"][ic]);
                ic += 1;
            }
        }
    }
    assert_eq!((ia, ib, ic), (1, 4, 4));
}

/// Happy-path rows for the `srdist` family without a libm site (`tstaml`,
/// `resexp`, `stcvzb`, `testcg`, `cont_ccore`, `test_mono`, `cont_rcore`,
/// `rescale_mesh`), from synthetic smooth models. The deferred-issue error
/// paths (#1369, #1370, #1371) are not covered.
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn srdist_routines_match_mesa_libadipls(rec: &Rec) {
    let from = |v: &[u64]| -> Vec<f64> {
        v.iter().map(|b| f64::from_bits(*b)).collect()
    };
    let one = |name: &str, k: usize| from(&rec[name][k]);

    let mut x = one("SX_TST_IN", 0);
    tstaml(&mut x, 12);
    same("tstaml", &x, &rec["SX_TST_OUT"][0]);

    for k in 0..2 {
        let (x, aa) = (one("SX_RX_X", k), one("SX_RX_AA", k));
        let (xn, data) = (one("SX_RX_XN", k), one("SX_RX_DAT", k));
        let mut an: Vec<f64> = (1..=14_u8)
            .flat_map(|n| {
                (1..=5_u8).map(move |i| f64::from(i) * 0.5 + f64::from(n))
            })
            .collect();
        an[12 * 5 + 4] = 4.2;
        an[13 * 5 + 4] = 3.0;
        let ioldex = if k == 0 { 2 } else { 1 };
        resexp(&x, &aa, 5, &xn, &mut an, 14, 5, &data, ioldex);
        same(&format!("resexp {k}"), &an, &rec["SX_RX_OUT"][k]);
    }

    for k in 0..6 {
        let (mut x, mut aa) = (one("SX_CV_X", k), one("SX_CV_AA", k));
        x.resize(13, 0.0);
        aa.resize(65, 0.0);
        let (mut nn, mut ncb1) = (12_usize, 0_usize);
        stcvzb(&mut x, &mut aa, &mut nn, 5, &mut ncb1).unwrap();
        same(
            &format!("stcvzb {k} scalars"),
            &[nn as f64, ncb1 as f64],
            &rec["SX_CV_SC"][k],
        );
        same(&format!("stcvzb {k} x"), &x[..nn], &rec["SX_CV_XO"][k]);
        same(
            &format!("stcvzb {k} aa"),
            &aa[..5 * nn],
            &rec["SX_CV_AO"][k],
        );
    }

    for (k, nd) in [(1_usize, 1_i32), (0, 0)] {
        let (x, aa) = (one("SX_DS_X", 0), one("SX_DS_AA", 0));
        let mut aa = aa;
        resdsc(&x, &mut aa, 12, &[6, 7], 1, 5, nd);
        let name = if nd == 1 { "SX_DS_O1" } else { "SX_DS_O0" };
        same(&format!("resdsc 1e-5 straddle {k}"), &aa, &rec[name][0]);
    }

    for k in 0..2 {
        let (x, aa) = (one("SX_CG_X", 0), one("SX_CG_AA", 0));
        let mut cg = if k == 0 { 1.0e6 } else { 1.0e-3 };
        testcg(&x, &aa, 5, 12, 0.4, &mut cg);
        same(&format!("testcg {k}"), &[cg], &rec["SX_CG_OUT"][k]);
    }

    for k in 0..3 {
        let (x, aa) = (one("SX_CC_X", k), one("SX_CC_AA", k));
        let adda4 = if k == 0 { 0.0 } else { 0.8 };
        let (hcore, nx) = cont_ccore(adda4, 2.5, &x, &aa, 12, 5).unwrap();
        same(
            &format!("cont_ccore {k}"),
            &[hcore, nx as f64],
            &rec["SX_CC_OUT"][k],
        );
    }

    for k in 0..3 {
        let x = one("SX_TM_X", k);
        let xn = one("SX_TM_XN", k);
        let mut xsi = one("SX_TM_IN", k);
        test_mono(&x, &xn, &mut xsi, 12).unwrap();
        same(&format!("test_mono {k}"), &xsi, &rec["SX_TM_OUT"][k]);
    }

    for k in 0..6 {
        let pad = |mut v: Vec<f64>, n: usize| {
            v.resize(n, 0.0);
            v
        };
        let mut x = pad(one("SX_RC_X", k), 40);
        let mut aa = pad(one("SX_RC_AA", k), 200);
        let mut xsi = pad(one("SX_RC_XSI", k), 40);
        let mut nh = 12_usize;
        let (icase, kdisc, sig1) = match k {
            0 => (1, 0, 0.02),
            1 => (1, 0, 0.25),
            3 => (2, 0, 0.02),
            4 => (2, 1, 0.25),
            _ => (2, 0, 0.25), // k = 2 and k = 5 (xsi large)
        };
        cont_rcore(
            &mut x,
            &mut aa,
            &mut nh,
            5,
            3,
            sig1,
            &mut xsi,
            &[1, 9],
            kdisc,
            icase,
        )
        .unwrap();
        same(
            &format!("cont_rcore {k} nh"),
            &[nh as f64],
            &rec["SX_RC_NH"][k],
        );
        same(&format!("cont_rcore {k} x"), &x[..nh], &rec["SX_RC_XO"][k]);
        same(
            &format!("cont_rcore {k} aa"),
            &aa[..5 * nh],
            &rec["SX_RC_AO"][k],
        );
        same(
            &format!("cont_rcore {k} xsi"),
            &xsi[..nh],
            &rec["SX_RC_XSIO"][k],
        );
    }

    for k in 0..2 {
        let x = one("SX_RM_X", k);
        let mut ww = one("SX_RM_WW", k);
        let mut xn = vec![0.0_f64; 12];
        let kdisc = k;
        rescale_mesh(
            &x,
            &mut ww,
            12,
            1.0,
            0.3,
            0.2,
            0.4,
            12,
            &mut xn,
            kdisc,
            &[6, 7],
            4,
            98,
        )
        .unwrap();
        same(&format!("rescale_mesh {k} ww"), &ww, &rec["SX_RM_WO"][k]);
        same(&format!("rescale_mesh {k} xn"), &xn, &rec["SX_RM_XN"][k]);
    }
}

/// With `nout <= 0` or `istdpr <= 0` upstream divides by zero in
/// `mod(n-1,nd)`; the port returns an explicit error instead.
#[test]
fn rescale_mesh_without_print_stride_returns_explicit_error() {
    let x: Vec<f64> = (1..=12_u8).map(|n| f64::from(n) / 12.0).collect();
    let mut ww = vec![1.0_f64; 144];
    let mut xn = vec![0.0_f64; 12];
    for (nout, istdpr) in [(0, 98), (4, 0), (-1, -1)] {
        let err = rescale_mesh(
            &x,
            &mut ww,
            12,
            1.0,
            0.3,
            0.2,
            0.4,
            12,
            &mut xn,
            0,
            &[],
            nout,
            istdpr,
        )
        .unwrap_err();
        assert!(err.to_string().contains("#1479"), "{err}");
    }
}

/// `delta1`, `delta2` and `delta3` on a 40-point model whose inputs sit on
/// values where glibc `pow(v, 2.0)` differs from `v*v` (`xi` at n = 5, `eta`
/// at n = 8, `x` at n = 11, `xi - el*eta` at n = 14, `xi + (el+1)*eta` at
/// n = 17), with `sig` such that `pow(freq, 4.0)` differs from the product.
/// `delta2` is run with constant `omgrtp` (`dom(nn) = 0`); the other branch
/// is an error path (#1320).
fn delta_squares_match_mesa_libadipls(rec: &Rec) {
    const NN: usize = 40;
    let x = fv(rec, "DL_X");
    let y = fv(rec, "DL_Y");
    let aa = fv(rec, "DL_AA");
    let om = fv(rec, "DL_OM");
    let omc = fv(rec, "DL_OMC");
    let u = fv(rec, "DL_U");
    let xis = fv(rec, "DL_XIS");
    let sig = fv(rec, "DL_SIG")[0];
    let mut cs = [0.0_f64; 50];
    cs[1] = 1.989e33;
    cs[2] = 6.96e10;
    cs[19] = 2.2;
    let (d1, d1as) = delta1(&cs, &x, &y, &aa, &om, 2, 5, NN, 2.0);
    same("delta1 el=2", &d1, &rec["DL_D1"][0]);
    same("delta1as el=2", &d1as, &rec["DL_D1A"][0]);
    let (d1, d1as) = delta1(&cs, &x, &y, &aa, &om, 2, 5, NN, 0.0);
    same("delta1 el=0", &d1, &rec["DL_D10"][0]);
    same("delta1as el=0", &d1as, &rec["DL_D10A"][0]);
    let (d2, d2as) =
        delta2(&cs, 0.7, &x, &y, &xis, &aa, &omc, 2, 5, NN, 2.0).unwrap();
    same("delta2", &d2, &rec["DL_D2"][0]);
    same("delta2as", &d2as, &rec["DL_D2A"][0]);
    let (d3, d3as) = delta3(&cs, &x, &y, &u, &aa, &om, sig, 2, 5, NN, 2.0);
    same("delta3", &d3, &rec["DL_D3"][0][..NN]);
    same("delta3as", &[d3as], &rec["DL_D3A"][0]);

    // Four-point models: with few points one ulp in a single integrand
    // value reaches the output bits (30 models, `el = 2`; the last six are chosen so glibc `pow` and crlibm `pow` differ at `x**3.` or `freq**4.`).
    for k in 0..rec["DM_X"].len() {
        let x = one_row(rec, "DM_X", k);
        let y = one_row(rec, "DM_Y", k);
        let aa = one_row(rec, "DM_AA", k);
        let om = one_row(rec, "DM_OM", k);
        let omc = one_row(rec, "DM_OMC", k);
        let u = one_row(rec, "DM_U", k);
        let xis = one_row(rec, "DM_XIS", k);
        let sig = one_row(rec, "DM_SIG", k)[0];
        let (d1, _) = delta1(&cs, &x, &y, &aa, &om, 2, 5, 4, 2.0);
        same(&format!("delta1 m{k}"), &d1, &rec["DM_D1"][k]);
        let (d1, _) = delta1(&cs, &x, &y, &aa, &om, 2, 5, 4, 0.0);
        same(&format!("delta1 el=0 m{k}"), &d1, &rec["DM_D10"][k]);
        let (d2, _) =
            delta2(&cs, 0.7, &x, &y, &xis, &aa, &omc, 2, 5, 4, 2.0).unwrap();
        same(&format!("delta2 m{k}"), &d2, &rec["DM_D2"][k]);
        let (d3, d3as) = delta3(&cs, &x, &y, &u, &aa, &om, sig, 2, 5, 4, 2.0);
        same(&format!("delta3 m{k}"), &d3, &rec["DM_D3"][k][..4]);
        same(&format!("delta3as m{k}"), &[d3as], &rec["DM_D3A"][k]);
    }

    // NaN rows (`delta3.d.o` operand order): row 0 has `oms2` = NaN and a
    // NaN of another payload in `om(2)` (the product's destination is
    // `oms2`), row 1 has NaN y(1,3), y(2,3) of different payloads (the last
    // sum's destination is `t4int`).
    for k in 0..rec["DN_X"].len() {
        let x = one_row(rec, "DN_X", k);
        let y = one_row(rec, "DN_Y", k);
        let aa = one_row(rec, "DN_AA", k);
        let om = one_row(rec, "DN_OM", k);
        let u = one_row(rec, "DN_U", k);
        let sg = one_row(rec, "DN_SIG", k);
        let mut csn = cs;
        csn[1] = sg[1];
        csn[2] = sg[2];
        let (d3, d3as) =
            delta3(&csn, &x, &y, &u, &aa, &om, sg[0], 2, 5, 4, 2.0);
        same(&format!("delta3 nan {k}"), &d3, &rec["DN_D3"][k][..4]);
        same(&format!("delta3as nan {k}"), &[d3as], &rec["DN_D3A"][k]);
    }
}

fn one_row(rec: &Rec, name: &str, k: usize) -> Vec<f64> {
    rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
}

/// `gm1ker` on six 14-point models: the `x(2)` of cases 1 and 2 is the
/// crlibm value of `epsufl**(1/(1+el))` for `el = 6.98`, one ulp below the
/// glibc value, so the `xx >= xlim` test (`gm1ker.n.d.f:62`) separates the
/// two. Each row also reads the unformatted record back (`write(idsgkr)
/// cs, nn, (x, wrk(1,n))`) and the persistent `k` of `common/varcon/`.
fn gm1ker_matches_mesa_libadipls(rec: &Rec) {
    const NN: usize = 14;
    let cprcns = Cprcns::default();
    for k in 0..rec["GK_X"].len() {
        let g = |name: &str| -> Vec<f64> {
            rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
        };
        let q = g("GK_IN");
        let mut cs = [0.0_f64; 50];
        cs.copy_from_slice(&g("GK_CS"));
        let el = q[0];
        let ell = el * (el + 1.0);
        let mut varcon = Varcon {
            ivarf: q[1] as i32,
            npvarf: 0,
            kvarfc: q[2] as i32,
        };
        let out = gm1ker(
            &g("GK_X"),
            &g("GK_Y"),
            &g("GK_AA"),
            q[3],
            3,
            5,
            NN,
            el,
            ell,
            ell.sqrt(),
            cprcns.epsufl,
            cprcns.eprufl,
            &cs,
            &mut varcon,
        )
        .unwrap();
        same(&format!("gm1ker {k} kernel"), &out.kernel, &rec["GK_W"][k]);
        same(&format!("gm1ker {k} x"), &out.x, &rec["GK_XR"][k]);
        same(&format!("gm1ker {k} cs"), &out.cs, &rec["GK_CSR"][k]);
        same(
            &format!("gm1ker {k} nn"),
            &[out.nn as f64],
            &rec["GK_NRD"][k],
        );
        same(
            &format!("gm1ker {k} k"),
            &[f64::from(varcon.kvarfc)],
            &rec["GK_K"][k],
        );
    }
}

/// `uhx` on four 24-point models: `rhskdbh` and `bckdbh` run inside three
/// `nrk` solves of the linear boundary-value problem (`uhx.d.f:44-78`). The
/// surface `x(nn)` is a value where `pow(x, 4.0)` differs from the product
/// and `aa(5,n)` is scaled so that the `x**6.` term of `B` shows in the
/// result.
fn uhx_matches_mesa_libadipls(rec: &Rec) {
    const NN: usize = 24;
    let mut cs = [0.0_f64; 50];
    cs[1] = 1.989e33;
    cs[2] = 6.96e10;
    for k in 0..rec["UH_X"].len() {
        let g = |name: &str| -> Vec<f64> {
            rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
        };
        let mut u = vec![0.0_f64; 2 * NN];
        uhx(&cs, &g("UH_X"), &mut u, &g("UH_AA"), &g("UH_OM"), 5, NN).unwrap();
        same(&format!("uhx {k}"), &u, &rec["UH_U"][k]);
    }
}

/// `sph` on six 24-point models: `rhskdbsph` and `bckdbsph` run inside three
/// `nrk` solves with one parameter and three boundary conditions
/// (`sph.d.f:99-124`). The surface scale puts a mesh point where
/// `pow(x, 2.0)` differs from `x*x` (`sl`, `sph.d.f:59`).
fn sph_matches_mesa_libadipls(rec: &Rec) {
    const NN: usize = 24;
    for k in 0..rec["SPH_X"].len() {
        let g = |name: &str| -> Vec<f64> {
            rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
        };
        let mut xis = vec![0.0_f64; 2 * NN];
        sph(
            &g("SPH_X"),
            &g("SPH_Y"),
            &mut xis,
            &g("SPH_AA"),
            &g("SPH_OM"),
            2.0,
            1.7,
            2,
            5,
            NN,
        )
        .unwrap();
        same(&format!("sph {k}"), &xis, &rec["SPH_XIS"][k]);
    }
}

/// `bckdbh` and `bckdbsph` called directly, at surface points where
/// `pow(x2, 4.0)` differs from the product (`uhx.d.f:166`).
fn boundary_conditions_match_mesa_libadipls(rec: &Rec) {
    let mut cs = [0.0_f64; 50];
    cs[1] = 1.989e33;
    cs[2] = 6.96e10;
    for k in 0..rec["BC_AQ"].len() {
        let g = |name: &str| -> Vec<f64> {
            rec[name][k].iter().map(|b| f64::from_bits(*b)).collect()
        };
        let (aq, q) = (g("BC_AQ"), g("BC_IN"));
        let (x1, x2) = (q[0], q[1]);
        let (y1, y2, zk) = ([q[2], q[3]], [q[4], q[5]], [q[6]]);
        let (mut gv, mut gd) = ([0.0_f64; 3], [0.0_f64; 4]);
        bckdbh(&cs, x1, x2, &y1, &y2, &aq, &mut gv, &mut gd, 2, 3);
        let got: Vec<f64> = gv[..2].iter().chain(&gd).copied().collect();
        same(&format!("bckdbh {k}"), &got, &rec["BC_H"][k]);
        let (mut gv, mut gd) = ([0.0_f64; 3], [0.0_f64; 9]);
        bckdbsph(x1, x2, &y1, &y2, &zk, &aq, &mut gv, &mut gd, 3, 3);
        same(&format!("bckdbsph {k} gd"), &gd, &rec["BC_S"][k]);
        same(&format!("bckdbsph {k} g"), &gv, &rec["BC_SG"][k]);
    }
}

/// `nrk` and `nrkm` on `y'' = -ak y` with `y(0) = a1` and `y(xe) = cr`, and
/// an initial-value version (`km = 2`) that skips the final boundary. The
/// outputs include `det`, which sums `log10(err)` at `nrk.d.f:258,420,497`
/// and `nrkm.d.f:335,536,669`.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn nrk_dets_match_mesa_libadipls(rec: &Rec) {
    let bits = |r: &[u64]| -> Vec<f64> {
        r.iter().map(|b| f64::from_bits(*b)).collect()
    };
    let mut nk = 0;
    for k in 0..rec["NK_IN"].len() {
        let rin = bits(&rec["NK_IN"][k]);
        let (ak, a1, a2, cr, bsc) = (rin[0], rin[1], rin[2], rin[3], rin[5]);
        let kmm = rin[4] as usize;
        let x = bits(&rec["NK_X"][k]);
        let nn = x.len();
        if kmm == 1 && nk < rec["NK_DET"].len() {
            let mut y = vec![0.0_f64; 4 * nn];
            let mut zk = [0.0_f64];
            let mut ea = vec![0.0_f64; 12];
            let mut det = 0.0_f64;
            let mut v = vec![1_usize, 2];
            let mut rhs = |_x: f64,
                           yy: &[f64],
                           _zk: &[f64],
                           _ap: &[f64],
                           _aq: &[f64],
                           f: &mut [f64],
                           fd: &mut [f64],
                           _h: &mut [f64],
                           _hd: &mut [f64],
                           ifd: usize,
                           _n: usize| {
                f[0] = yy[1];
                f[1] = -ak * yy[0];
                fd[0] = 0.0;
                fd[ifd] = 1.0;
                fd[1] = -ak;
                fd[ifd + 1] = 0.0;
            };
            let mut bc = |_x1: f64,
                          _x2: f64,
                          y1: &[f64],
                          y2: &[f64],
                          _zk: &[f64],
                          _ap: &[f64],
                          _aq: &[f64],
                          g: &mut [f64],
                          gd: &mut [f64],
                          ig: usize,
                          _id: usize,
                          _n: usize| {
                g[0] = bsc * (y1[0] - a1);
                g[1] = y2[0] - cr;
                gd[0] = bsc;
                gd[ig] = 0.0;
                gd[1] = 1.0;
                gd[ig + 1] = 0.0;
            };
            nrk(
                &x,
                &mut y,
                &mut zk,
                &[],
                &[],
                &mut rhs,
                &mut bc,
                NrkDims {
                    ii: 2,
                    kk: 0,
                    ka: 1,
                    kb: 1,
                    ki: 0,
                    nn,
                    id: 4,
                },
                1.0,
                &mut ea,
                &mut det,
                &mut v,
                0,
            )
            .unwrap();
            same(&format!("nrk {k} det"), &[det], &rec["NK_DET"][nk]);
            // Only `ea(1:ii, 1:3)` is written by `nrk`; the rest of the `id = 4`
            // leading dimension is uninitialised.
            let ea_ii: Vec<f64> =
                (0..3).flat_map(|j| [ea[4 * j], ea[4 * j + 1]]).collect();
            same(&format!("nrk {k} ea"), &ea_ii, &rec["NK_EA"][nk]);
            same(&format!("nrk {k} y"), &y, &rec["NK_Y"][nk]);
            nk += 1;
        }
        let mut y = vec![0.0_f64; 4 * nn];
        let mut zk = [0.0_f64];
        let mut ea = vec![0.0_f64; 12];
        let mut det = 0.0_f64;
        let mut v = [1_i64, 2, 0, 0, 0, 0, 0, 0];
        let mut st = NrkmState::default();
        let mut rhs = |_x: f64,
                       yy: &[f64],
                       _zk: &[f64],
                       _ap: &[f64],
                       _aq: &[f64],
                       f: &mut [f64],
                       fd: &mut [f64],
                       _h: &mut [f64],
                       _d: &mut [f64],
                       ia: usize,
                       _n: usize,
                       _nu: usize| {
            f[0] = yy[1];
            f[1] = -ak * yy[0];
            fd[0] = 0.0;
            fd[ia] = 1.0;
            fd[1] = -ak;
            fd[ia + 1] = 0.0;
        };
        let mut bc = |_x1: f64,
                      _x2: f64,
                      y1: &[f64],
                      y2: &[f64],
                      _zk1: &[f64],
                      _zk2: &[f64],
                      _ap: &[f64],
                      _aq: &[f64],
                      g: &mut [f64],
                      gs: &mut [f64],
                      ia: usize,
                      _n: usize,
                      nu: usize| {
            if nu == 1 {
                g[0] = bsc * (y1[0] - a1);
                gs[0] = bsc;
                if kmm == 2 {
                    g[1] = bsc * (y1[1] - a2);
                    gs[ia + 1] = bsc;
                }
                NrkmBcOut {
                    km: if kmm == 2 { 2 } else { 1 },
                    ii: 2,
                    kk: 0,
                    nn,
                }
            } else {
                g[0] = y2[0] - cr;
                gs[0] = 1.0;
                NrkmBcOut::default()
            }
        };
        nrkm(
            &x,
            &mut y,
            &mut zk,
            &[],
            &[],
            &mut rhs,
            &mut bc,
            NrkmDims {
                ii: 2,
                kk: 0,
                nr: 1,
                ki: 0,
                nn,
                id: 4,
            },
            1.0,
            &mut ea,
            &mut det,
            &mut v,
            &mut st,
        )
        .unwrap();
        same(&format!("nrkm {k} det"), &[det], &rec["NM_DET"][k]);
        same(&format!("nrkm {k} y"), &y, &rec["NM_Y"][k]);
    }
    assert_eq!(nk, rec["NK_DET"].len());
}

#[test]
fn gensr_oracle_matches_mesa_libadipls_and_reads_every_record() {
    let rec = records();
    derive_and_deriv2_match_mesa_libadipls_bit_for_bit(&rec);
    leq_aramax_vinta_danorm_lir_match_mesa_libadipls_bit_for_bit(&rec);
    derivk_and_vintk_match_mesa_libadipls_bit_for_bit(&rec);
    lininh4_matches_mesa_libadipls_bit_for_bit(&rec);
    lininh_matches_mesa_libadipls_forward_and_inward(&rec);
    gravpo_matches_mesa_libadipls_on_thinned_and_unthinned_meshes(&rec);
    testri_matches_mesa_libadipls_for_reject_and_accept_branches(&rec);
    eiginh_matches_mesa_libadipls_forward_and_inward(&rec);
    intrinsic_calls_match_mesa_libadipls(&rec);
    varfrq_matches_mesa_libadipls(&rec);
    rotation_matches_mesa_libadipls(&rec);
    adirhs_matches_mesa_libadipls(&rec);
    srdist_logs_match_mesa_libadipls(&rec);
    srdist_routines_match_mesa_libadipls(&rec);
    delta_squares_match_mesa_libadipls(&rec);
    gm1ker_matches_mesa_libadipls(&rec);
    uhx_matches_mesa_libadipls(&rec);
    boundary_conditions_match_mesa_libadipls(&rec);
    sph_matches_mesa_libadipls(&rec);
    nrk_dets_match_mesa_libadipls(&rec);
    let used = rec.used.borrow();
    let mut unread: Vec<&String> =
        rec.map.keys().filter(|k| !used.contains(*k)).collect();
    unread.sort();
    assert!(unread.is_empty(), "oracle records never read: {unread:?}");
}
