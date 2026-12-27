// SPDX-License-Identifier: GPL-3.0-or-later
//! The element-diffusion face kernel against the frozen engine's routines
//! (`#2225`): the class map against `set_diffusion_classes`, and the face
//! composition and velocities against `get1_CXZn_face` and
//! `get1_coeffs_face` on the same inputs, at three faces of the
//! `1.5M_with_diffusion` main sequence (and at every face of four captured
//! models when `SPYRES_DIFFUSION_CAPTURES` names them).
//!
//! The engine's pairs with the electrons ([`Paquette`]) are held bit for
//! bit to the frozen Paquette routine first. The typical charges come from
//! the frozen ionization and the
//! degeneracy and free electrons from the engine's EOS, the same for both.
//!
//! Classes above X = 1e-6 are held to 1e-9 of their own frozen velocity.
//! Below it MESA's velocities lose accuracy as about `1e-16 / X`, since it
//! factors the system in its own units: a 50-digit solve of the same f64
//! matrices agrees with the engine's scaled and refined solve within
//! 2.3e-15 at the faces where the two differ most, and with MESA's by up to
//! 3.3e-6 (he3 at X 1.4e-9, model 425). Those classes are reported against
//! the frozen kernel, and held instead to the trace limit, in which a
//! class's velocity no longer depends on its own abundance.

use std::path::Path;
use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_eos::{I_ETA, I_LN_FREE_E};
use spyres_next_capture::Capture;
use spyres_next_eos::FastEos;
use spyres_next_num::{Arithmetic, Exact, MathPolicy};
use spyres_next_star::consts::{AMU, BOLTZM, G, M_ELECTRON, PI, Q_ELECTRON};
use spyres_next_star::element_diffusion::{
    class_map, face_composition, face_velocities, CellComposition,
    FaceComposition, FaceControls, FaceState, FaceVelocities, PairCoefficients,
    Paquette,
};
use spyres_star::diffusion::{diffusion::set_diffusion_classes, support};

/// Mass numbers of basic.net's species: h1 he3 he4 c12 n14 o16 ne20 mg24.
const BASIC_A: [f64; 8] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];
const BASIC_Z: [u8; 8] = [1, 2, 2, 6, 7, 8, 10, 12];

#[test]
fn the_class_map_is_mesas_for_the_case_and_the_default_classes() {
    // The case's eight classes (inlist_1.5M_with_diffusion:119-126) and
    // MESA's default five (controls.defaults: 2, 3, 4, 16, 10000).
    let case = [2.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 10000.0];
    let default = [2.0, 3.0, 4.0, 16.0, 10000.0];
    for (nc, a_max) in [(8, &case[..]), (5, &default[..])] {
        assert_eq!(
            class_map(&BASIC_A, a_max, nc, false),
            set_diffusion_classes(nc, &BASIC_A, a_max, false),
            "{nc} classes"
        );
    }
    assert_eq!(
        class_map(&BASIC_A, &default, 5, false),
        [0, 1, 2, 3, 3, 3, 4, 4]
    );
    assert_eq!(
        class_map(&BASIC_A, &[], 8, true),
        set_diffusion_classes(8, &BASIC_A, &[], true)
    );
}

#[test]
fn a_cells_concentrations_make_unit_charge_per_electron() {
    let a = particle_masses();
    let x = [0.7, 1e-5, 0.28, 3e-3, 1e-3, 9e-3, 2e-3, 7e-4];
    let z = [1.0, 2.0, 2.0, 5.9, 6.8, 7.7, 9.5, 11.0];
    let c = CellComposition::new(&x, &z, &a);
    let ions: f64 = (0..8).map(|j| c.z[j] * c.c[j]).sum();
    assert!((ions - 1.0).abs() < 1e-15, "{ions}");
    let ac: f64 = (0..8).map(|j| a[j] * c.c[j]).sum();
    assert_eq!(c.x[8], a[8] / ac);
    assert_eq!((c.c[8], c.z[8]), (1.0, -1.0));
}

/// The frozen engine's Paquette coefficients for every pair, the reference
/// of the engine's.
struct FrozenPaquette;

impl PairCoefficients for FrozenPaquette {
    fn fill(
        &self,
        rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    ) {
        let m = a.len();
        let (mut d, mut ath) = (vec![0.0; m * m], vec![0.0; m * m]);
        spyres_star::diffusion::paquette_coeffs::paquette_coefficients(
            rho, t, m, a, charge, nd, &mut d, kdiff, zdiff, zdiff1, zdiff2,
            &mut ath,
        );
    }

    // `fill` has filled every pair.
    fn fill_ion_pairs(
        &self,
        _rho: f64,
        _t: f64,
        _a: &[f64],
        _charge: &[f64],
        _nd: &[f64],
        _kdiff: &mut [f64],
        _zdiff: &mut [f64],
        _zdiff1: &mut [f64],
        _zdiff2: &mut [f64],
    ) {
    }
}

/// The frozen engine's strict math (MESA's `crmath`: `exp` rounded down,
/// `log` toward zero, `pow` through them), to evaluate the engine's
/// formulas in MESA's library.
#[derive(Debug, Clone, Copy, Default)]
struct MesaMath;

impl MathPolicy for MesaMath {
    const ARITHMETIC: Arithmetic = Arithmetic::Exact;
    fn exp(x: f64) -> f64 {
        spyres_math::exp(x)
    }
    fn ln(x: f64) -> f64 {
        spyres_math::log(x)
    }
    fn log10(x: f64) -> f64 {
        spyres_math::log10(x)
    }
    fn pow(x: f64, y: f64) -> f64 {
        spyres_math::pow(x, y)
    }
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

/// The engine's and the frozen routine's four outputs for the pairs with
/// the electrons, over basic.net's ions fully ionized from 1e3 to 1e9 K
/// and 1e-30 to 1e3 g cm^-3, with the count of pairs in each of
/// Paquette's ranges of `psi`.
fn electron_pairs<P: PairCoefficients>(
    ours: &P,
) -> (Vec<[(f64, f64); 4]>, [u32; 4]) {
    let a = particle_masses();
    let x = [0.7, 1e-5, 0.28, 3e-3, 1e-3, 1e-2, 2e-3, 1e-3];
    let charge: Vec<f64> = BASIC_Z
        .iter()
        .map(|&z| f64::from(z))
        .chain([-1.0])
        .collect();
    let m = a.len();
    let e = m - 1;
    let mut out = Vec::new();
    let mut branches = [0_u32; 4];
    for it in 0..=12 {
        let t = Exact::pow(10.0, 3.0 + 0.5 * f64::from(it));
        for ir in 0..=33 {
            let rho = Exact::pow(10.0, -30.0 + f64::from(ir));
            let mut nd: Vec<f64> =
                (0..8).map(|i| rho * x[i] / (a[i] * AMU)).collect();
            nd.push((0..8).map(|i| charge[i] * nd[i]).sum());
            let mut p = vec![vec![0.0; m * m]; 4];
            let mut q = vec![vec![0.0; m * m]; 4];
            if let [k, z0, z1, z2] = &mut p[..] {
                ours.fill(rho, t, &a, &charge, &nd, k, z0, z1, z2);
            }
            if let [k, z0, z1, z2] = &mut q[..] {
                FrozenPaquette.fill(rho, t, &a, &charge, &nd, k, z0, z1, z2);
            }
            for (s, i) in (0..m).map(|i| (e, i)).chain((0..e).map(|i| (i, e))) {
                let idx = s * m + i;
                out.push(core::array::from_fn(|w| (p[w][idx], q[w][idx])));
                branches[psi_branch(t, &charge, &nd, s, i)] += 1;
            }
        }
    }
    (out, branches)
}

#[test]
fn the_electron_pairs_are_the_frozen_paquette_routines_in_mesas_math_library() {
    // The engine's formulas in MESA's math library reproduce the frozen
    // routine bit for bit, in every range of psi: the evaluation and the
    // tables are the same.
    let (pairs, branches) = electron_pairs(&Paquette::<MesaMath>::new());
    for (n, outs) in pairs.iter().enumerate() {
        for (w, (p, q)) in outs.iter().enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "pair {n} output {w}");
        }
    }
    println!(
        "pairs below psi -7, on the splines, in (3, 4), at 4 and above: \
         {branches:?}"
    );
    assert!(branches.iter().all(|&n| n > 0), "{branches:?}");
}

#[test]
fn the_electron_pairs_in_exact_arithmetic_differ_from_mesas_by_its_rounding() {
    // Under Exact (round to nearest) the four outputs move from those in
    // MESA's directed-rounding library by up to 3.5e-13. The library is the
    // only difference (the test above); pow in the ion spacing differs by
    // 5e-15 and psi by an ulp, and how that grows to 1e-13 was not traced
    // term by term.
    let (pairs, _) = electron_pairs(&Paquette::<Exact>::new());
    let mut worst = [0.0_f64; 4];
    for outs in &pairs {
        for (w, (p, q)) in outs.iter().enumerate() {
            worst[w] = worst[w].max((p - q).abs() / q.abs());
        }
    }
    println!("kdiff, zdiff, zdiff1, zdiff2 worst relative: {worst:?}");
    assert!(worst.iter().all(|&d| d <= 1e-12), "{worst:?}");
}

/// Which of Paquette's ranges a pair's `psi` falls in: below -7, the
/// splines, (3, 4), and 4 and above.
fn psi_branch(t: f64, z: &[f64], nd: &[f64], s: usize, i: usize) -> usize {
    let e = nd.len() - 1;
    let kt = BOLTZM * t;
    let ni: f64 = nd[..e].iter().sum();
    let nzz: f64 = (0..e).map(|j| z[j] * z[j] * nd[j]).sum();
    let ion2 = Exact::pow(3.0 / (4.0 * PI * ni), 2.0 / 3.0);
    let debye2 = kt / (4.0 * PI * Q_ELECTRON * Q_ELECTRON * (nd[e] + nzz));
    let g = 4.0 * kt / (Q_ELECTRON * Q_ELECTRON * z[s]);
    let gamma2 = g * g * debye2.max(ion2) / (z[i] * z[i]);
    let psi = Exact::ln(Exact::ln(1.0 + gamma2));
    match psi {
        p if p < -7.0 => 0,
        p if p <= 3.0 => 1,
        p if p < 4.0 => 2,
        _ => 3,
    }
}

fn particle_masses() -> Vec<f64> {
    let mut a = BASIC_A.to_vec();
    a.push(M_ELECTRON / AMU);
    a
}

/// Face inputs from the frozen capture of `1.5M_with_diffusion` (part 1,
/// model 250, `p1_mid-ms`, surface first), as IEEE-754 bits: cell masses
/// (outer, inner), ln rho, ln T, ln P of the two cells, ln r at this face,
/// at the outer cell's outer face and the inner cell's inner face, the
/// mass exterior to the face, the star's mass, then the eight mass
/// fractions of the outer and the inner cell.
#[allow(clippy::unreadable_literal)]
const FACES: [[u64; 29]; 3] = [
    [
        0x44DCE4101930A60C,
        0x44DCE4101930A656,
        0xC02E5FBC635774CE,
        0xC02E5A6BEAEB9478,
        0x4025C71C1C231D71,
        0x4025CA61075DDFEA,
        0x402D42F18A26D868,
        0x402D4B92B07DF705,
        0x4039880095CDB8FF,
        0x40398806B039E1C3,
        0x403987FA8B15A8A0,
        0x453B05F0658DEFA0,
        0x46E261BC86C8D2F1,
        0x3FEFFFFFFFFFFFD2,
        0x3CD1B07179D4A240,
        0x3CD19875AAC21123,
        0x3CC9B14D9B5B531D,
        0x3CC91D4D864274F3,
        0x3CC7A8C1DC50FB77,
        0x3CC55A75ABA394E9,
        0x3CC383A4274DE9C7,
        0x3FEFFFFFFFFFFFD2,
        0x3CD2389B32DB4C11,
        0x3CD198089C5CB3C8,
        0x3CC9B1BB1917D775,
        0x3CC91D8D43DAF180,
        0x3CC7A91CD60FE873,
        0x3CC55A8AF5645C07,
        0x3CC383988DA5A1BB,
    ],
    [
        0x4659141135D6E515,
        0x46592B916CCD3186,
        0x4005F0684AB4EA53,
        0x4006053143A17D95,
        0x40300EA10A21AA1D,
        0x40300F721E7574ED,
        0x4042C0D6D46501F3,
        0x4042C289A3BCA89A,
        0x4037D2A954BC9B49,
        0x4037D39C58443240,
        0x4037D1B52EEE8BD0,
        0x46D267CFE9A29B17,
        0x46E261BC86C8D2F1,
        0x3FE63ED0DAEB9C78,
        0x3F41453936AAF0A5,
        0x3FD231A8A23DD69E,
        0x3F6B15D585E6C2D9,
        0x3F533EBFDE55B654,
        0x3F83364F956B620C,
        0x3F6114A4E0BF0190,
        0x3F70B3367E27AAE7,
        0x3FE63DD5F59A8B6E,
        0x3F40E9A0243FE010,
        0x3FD233C2679605E2,
        0x3F6B005D79C834DD,
        0x3F5371835D884D94,
        0x3F8336779ED7623D,
        0x3F6114C6173A33C4,
        0x3F70B3556B1EC8BE,
    ],
    [
        0x462C513B3FDDB19C,
        0x461C513B3FDDB19C,
        0x4010AB9A753AF676,
        0x4010B0C60D95F2C6,
        0x4030983CA89AA2CD,
        0x403098616984CE01,
        0x4043A562E9150C4A,
        0x4043A590C1A85DF0,
        0x4036F4B82555FF45,
        0x4036F527A0480488,
        0x4036F480794BFD38,
        0x46E0AACCF7A963C6,
        0x46E261BC86C8D2F1,
        0x3FDEBFFB92A2CD54,
        0x3EE5A6EEDD0D583A,
        0x3FDFD0F5AE0A5476,
        0x3EF98C5F6EB5CFF4,
        0x3F7896BC11D919E1,
        0x3F83D9726FC382FC,
        0x3F628F5B35397C21,
        0x3F720E0171DD7381,
        0x3FDE75B5AC0EDE75,
        0x3EE54CC306FEA04C,
        0x3FE00D066CA6907E,
        0x3EF9BE5E3543ABDD,
        0x3F78BFE4D04BE91A,
        0x3F83E0191960306D,
        0x3F629E1730E9AA66,
        0x3F721BD74DC6423A,
    ],
];

struct Face {
    comp: FaceComposition,
    state: FaceState,
    /// Inputs of the frozen routines.
    cells_c: Vec<f64>,
    cells_x: Vec<f64>,
    cells_z: Vec<f64>,
    alfa: f64,
    d_dr: f64,
    dln_rho_dr: f64,
    dln_p_dr: f64,
    r_mid: [f64; 2],
}

/// Class mass fractions floored and normalised as MESA's solve takes them
/// (`diffusion.f90`, before `get_matrix_coeffs`).
fn classes(x: &[f64]) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|v| v.max(1e-50)).collect();
    let s: f64 = x.iter().sum();
    x.iter().map(|v| v / s).collect()
}

/// Names of basic.net's species, network order.
const NAMES: [&str; 8] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];

/// The engine's EOS for basic.net.
fn eos() -> &'static FastEos {
    static EOS: OnceLock<FastEos> = OnceLock::new();
    EOS.get_or_init(|| {
        let cat = NuclideCatalog::builtin_ref();
        let ids = NAMES
            .iter()
            .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
            .collect();
        FastEos::new(ids).expect("EOS")
    })
}

/// A cell's typical charges from the frozen ionization (the engine borrows
/// it) with MESA's inputs, `abar` and `abar * free_e`
/// (`mod_typical_charge.f90:63`), and its degeneracy parameter `eta`, both
/// from the engine's EOS at the species' mass fractions `x`.
fn charges_and_eta(x: &[f64; 8], ln_rho: f64, ln_t: f64) -> (Vec<f64>, f64) {
    let r = eos().eval_zone(ln_rho, ln_t, x, 0).expect("EOS");
    let free_e = Exact::exp(r.res[I_LN_FREE_E]);
    let abar = 1.0 / (0..8).map(|j| x[j] / BASIC_A[j]).sum::<f64>();
    let ln10 = core::f64::consts::LN_10;
    let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_rho));
    let z = BASIC_Z
        .iter()
        .map(|&iz| {
            spyres_ionization::typical_charge::get_typical_charge(
                usize::from(iz),
                abar,
                abar * free_e,
                t,
                ln_t / ln10,
                rho,
                ln_rho / ln10,
            )
        })
        .collect();
    (z, r.res[I_ETA])
}

/// The inputs of one face between an outer and an inner cell.
struct FaceInput {
    /// Cell masses (g), outer then inner.
    dm: [f64; 2],
    /// ln rho, ln T and ln P of the two cells.
    ln_rho: [f64; 2],
    ln_t: [f64; 2],
    ln_p: [f64; 2],
    /// Radius of this face, of the outer cell's outer face and of the inner
    /// cell's inner face (cm).
    r: [f64; 3],
    /// Mass exterior to the face and the star's mass (g).
    xm: f64,
    mass: f64,
    /// Mass fractions of the eight species, outer and inner cell.
    x: [[f64; 8]; 2],
}

impl FaceInput {
    fn from_bits(bits: &[u64; 29]) -> Self {
        let v: Vec<f64> = bits.iter().map(|b| f64::from_bits(*b)).collect();
        let eight = |o: usize| -> [f64; 8] { v[o..o + 8].try_into().unwrap() };
        Self {
            dm: [v[0], v[1]],
            ln_rho: [v[2], v[3]],
            ln_t: [v[4], v[5]],
            ln_p: [v[6], v[7]],
            r: [Exact::exp(v[8]), Exact::exp(v[9]), Exact::exp(v[10])],
            xm: v[11],
            mass: v[12],
            x: [eight(13), eight(21)],
        }
    }
}

fn face(inp: &FaceInput) -> Face {
    let [dm_o, dm_i] = inp.dm;
    let (rho_o, rho_i) = (Exact::exp(inp.ln_rho[0]), Exact::exp(inp.ln_rho[1]));
    let (t_o, t_i) = (Exact::exp(inp.ln_t[0]), Exact::exp(inp.ln_t[1]));
    let [r, r_out, r_in] = inp.r;
    let (xm, mass) = (inp.xm, inp.mass);
    let (x_o, x_i) = (classes(&inp.x[0]), classes(&inp.x[1]));
    let a = particle_masses();
    let (z_o, _) = charges_and_eta(&inp.x[0], inp.ln_rho[0], inp.ln_t[0]);
    let (z_i, eta) = charges_and_eta(&inp.x[1], inp.ln_rho[1], inp.ln_t[1]);
    let outer = CellComposition::new(&x_o, &z_o, &a);
    let inner = CellComposition::new(&x_i, &z_i, &a);
    let alfa = dm_o / (dm_o + dm_i);
    let rho = alfa * rho_i + (1.0 - alfa) * rho_o;
    let t = alfa * t_i + (1.0 - alfa) * t_o;
    let d_dr = 4.0 * PI * r * r * rho / f64::midpoint(dm_o, dm_i);
    let dln_rho_dr = d_dr * (inp.ln_rho[0] - inp.ln_rho[1]);
    let comp = face_composition(&outer, &inner, &a, alfa, d_dr, dln_rho_dr);
    let mid = |p: f64, q: f64| {
        Exact::pow(f64::midpoint(p * p * p, q * q * q), 1.0 / 3.0)
    };
    let r_mid = [mid(r_out, r), mid(r, r_in)];
    let state = FaceState {
        t,
        rho,
        eta,
        grav: G * (mass - xm) / (r * r),
        dln_t_dr: d_dr * (inp.ln_t[0] - inp.ln_t[1]),
        limit_coeff: 1.0,
        xm,
        dr: r_mid[0] - r_mid[1],
        dt: 5e6 * spyres_next_star::consts::YEAR,
        gam: 0.0,
    };
    let cat = |p: &[f64], q: &[f64]| [p, q].concat();
    Face {
        cells_c: cat(&outer.c, &inner.c),
        cells_x: cat(&outer.x, &inner.x),
        cells_z: cat(&outer.z, &inner.z),
        comp,
        state,
        alfa,
        d_dr,
        dln_rho_dr,
        dln_p_dr: d_dr * (inp.ln_p[0] - inp.ln_p[1]),
        r_mid,
    }
}

/// The frozen face composition and velocities on the same inputs.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn frozen(f: &Face, ctl: &FaceControls) -> (FaceComposition, FaceVelocities) {
    let a = particle_masses();
    let (m, nc) = (a.len(), a.len() - 1);
    let mut c = vec![0.0; m];
    let mut x = vec![0.0; m];
    let mut z = vec![0.0; m];
    let mut c_div_x = vec![0.0; m];
    let mut dc_dr = vec![0.0; m];
    let mut dlnne = 0.0;
    support::get1_cxzn_face(
        1,
        nc,
        m,
        &f.cells_c,
        &f.cells_x,
        &f.cells_z,
        &a,
        f.alfa,
        f.d_dr,
        f.dln_rho_dr,
        &mut c,
        &mut x,
        &mut z,
        &mut c_div_x,
        &mut dc_dr,
        &mut dlnne,
    );
    let s = &f.state;
    let msun = spyres_next_star::consts::M_SUN;
    let mut v = FaceVelocities {
        v_advection: vec![0.0; nc],
        v_lnp: vec![0.0; nc],
        v_lnt: vec![0.0; nc],
        v_rad: vec![0.0; nc],
        sigma_lnc: vec![0.0; nc * nc],
        v_total: vec![0.0; nc],
        e_apr: [0.0; 3],
        e_ax: vec![0.0; m],
    };
    let (mut ear, mut gap, mut gat, mut gar) = (0.0, 0.0, 0.0, 0.0);
    let mut g_ax = vec![0.0; m];
    let [mut eap, mut eat, _] = v.e_apr;
    support::get1_coeffs_face(
        1,
        nc,
        m,
        false,
        false,
        ctl.use_caplan,
        s.gam,
        s.rho,
        s.t,
        s.limit_coeff,
        ctl.v_max,
        f.dln_p_dr,
        s.dln_t_dr,
        s.grav,
        dlnne,
        ctl.vlimit_dm_full_on * msun,
        ctl.vlimit_dm_full_off * msun,
        ctl.vlimit,
        s.xm,
        &f.r_mid,
        s.dt,
        &a,
        &x,
        &z,
        &c,
        &ctl.class_factor,
        &vec![0.0; m],
        true,
        s.eta,
        ctl.eta_full_on,
        ctl.eta_full_off,
        false,
        &mut v.v_advection,
        &mut v.v_lnp,
        &mut v.v_lnt,
        &mut v.v_rad,
        &mut eap,
        &mut eat,
        &mut ear,
        &mut v.e_ax,
        &mut gap,
        &mut gat,
        &mut gar,
        &mut g_ax,
        &mut v.sigma_lnc,
    )
    .expect("frozen face");
    v.e_apr = [eap, eat, ear];
    for i in 0..nc {
        let mut vt = v.v_advection[i];
        for j in 0..nc {
            vt -= v.sigma_lnc[i * nc + j] * dc_dr[j] / c[j];
        }
        v.v_total[i] = vt;
    }
    let comp = FaceComposition {
        x,
        z,
        c,
        c_div_x,
        dc_dr,
        dlnne_dr: dlnne,
    };
    (comp, v)
}

/// Classes above this abundance in both cells are held to [`CLASS_TOL`]
/// of their own frozen velocity; below it MESA's own rounding dominates
/// (module docs).
const X_HELD: f64 = 1e-6;

/// Tolerance of a held class, relative to its own frozen value. Measured:
/// within 9.2e-10 over every face of four models (he3's advective
/// velocity at X 1e-6, model 425), 6.0e-10 for `v_total`.
const CLASS_TOL: f64 = 1e-9;

/// MESA sets the advective velocity of a class below this to zero and
/// keeps its concentration terms (`diffusion_support.f90:671`).
const X_ZEROED: f64 = 1e-15;

/// The parts compared class by class.
const PARTS: [&str; 5] =
    ["v_total", "v_advection", "v_lnp", "v_lnt", "sigma_lnc row"];

/// What one face's comparison found.
struct Checked {
    /// Advective velocities per class (cm s^-1).
    v_advection: Vec<f64>,
    /// Per part of [`PARTS`]: the largest difference over the held
    /// classes, relative to each class's own frozen value, and its class.
    held: [(f64, usize); 5],
    /// Largest difference of `v_total` from the frozen kernel over the
    /// classes between [`X_ZEROED`] and [`X_HELD`] (reported), and its
    /// class.
    trace: (f64, usize),
}

/// Difference of class `i` relative to its own frozen value, or to 1e-10
/// of the largest frozen entry where its own is smaller.
fn rel_class(ours: &[f64], theirs: &[f64], i: usize) -> f64 {
    let big = theirs.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    rel_to(ours[i], theirs[i], theirs[i].abs().max(1e-10 * big))
}

/// `|ours - theirs| / den`, or `|ours|` where `den` is zero.
fn rel_to(ours: f64, theirs: f64, den: f64) -> f64 {
    if den == 0.0 {
        return ours.abs();
    }
    (ours - theirs).abs() / den
}

/// Compares one face with the frozen kernel: the composition within 1e-14
/// always; when `enforce`, every held class's `v_total` and advective part
/// within [`CLASS_TOL`] of their own frozen values, its gravity and
/// thermal parts within [`CLASS_TOL`] of its `v_total` (or of 1e-6 of the
/// face's largest velocity or part, where its own is smaller), its row of
/// `sigma_lnc` within [`CLASS_TOL`] of the row's largest entry, the
/// coefficients of the field within [`CLASS_TOL`] of their largest entry,
/// and a zero advective velocity below [`X_ZEROED`], as MESA's.
#[allow(clippy::many_single_char_names)]
fn check(name: &str, f: &Face, ctl: &FaceControls, enforce: bool) -> Checked {
    let a = particle_masses();
    let (fc, fv) = frozen(f, ctl);
    let comp_err = [
        rel(&f.comp.x, &fc.x),
        rel(&f.comp.z, &fc.z),
        rel(&f.comp.c, &fc.c),
        rel(&f.comp.c_div_x, &fc.c_div_x),
        rel(&f.comp.dc_dr, &fc.dc_dr),
        rel(&[f.comp.dlnne_dr], &[fc.dlnne_dr]),
    ];
    assert!(
        comp_err.iter().all(|e| *e <= 1e-14),
        "{name}: composition {comp_err:?}"
    );
    let v = face_velocities::<Exact>(
        &a,
        &f.comp,
        &f.state,
        ctl,
        &Paquette::<Exact>::new(),
    )
    .expect("face");
    let nc = 8;
    let mut held = [(0.0_f64, 0_usize); 5];
    let mut trace = (0.0_f64, 0_usize);
    for i in 0..nc {
        let x = f.cells_x[i].min(f.cells_x[9 + i]);
        if x > X_HELD {
            let row = |s: &[f64]| -> f64 {
                let r = &s[i * nc..(i + 1) * nc];
                let big = fv.sigma_lnc[i * nc..(i + 1) * nc]
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                r.iter()
                    .zip(&fv.sigma_lnc[i * nc..(i + 1) * nc])
                    .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs() / big))
            };
            // The gravity and thermal parts are measured in the class's
            // own velocity, floored at 1e-6 of the face's largest velocity
            // or part, so that CLASS_TOL of the floor is 1e-15 of it: a
            // part small by cancellation (hydrogen's at X near 1 balances
            // the traces' parts, 1e15 times larger) or of a class near
            // X_HELD keeps MESA's rounding, up to 2.6e-1 and 3.6e-9 of the
            // part, where a 50-digit solve of the same matrix agrees with
            // ours within 1.2e-15 (#2225).
            let big = [&fv.v_total, &fv.v_lnp, &fv.v_lnt]
                .iter()
                .flat_map(|p| p.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let own = fv.v_total[i].abs().max(1e-6 * big);
            let errs = [
                rel_class(&v.v_total, &fv.v_total, i),
                rel_class(&v.v_advection, &fv.v_advection, i),
                rel_to(v.v_lnp[i], fv.v_lnp[i], own),
                rel_to(v.v_lnt[i], fv.v_lnt[i], own),
                row(&v.sigma_lnc),
            ];
            for (p, e) in errs.iter().enumerate() {
                if enforce {
                    assert!(
                        *e <= CLASS_TOL,
                        "{name}: {} of {} (X {x:e}) off by {e:e}",
                        PARTS[p],
                        NAMES[i]
                    );
                }
                if *e > held[p].0 {
                    held[p] = (*e, i);
                }
            }
        } else if f.comp.x[i] >= X_ZEROED {
            let e = rel_class(&v.v_total, &fv.v_total, i);
            if e > trace.0 {
                trace = (e, i);
            }
        } else if enforce {
            assert!(
                v.v_advection[i] == 0.0 && fv.v_advection[i] == 0.0,
                "{name}: {} below {X_ZEROED:e} keeps an advective velocity",
                NAMES[i]
            );
        }
    }
    if enforce {
        for (what, e) in [
            ("e_ap e_at", rel(&v.e_apr, &fv.e_apr)),
            ("e_ax", rel(&v.e_ax, &fv.e_ax)),
        ] {
            assert!(e <= CLASS_TOL, "{name}: {what} off by {e:e}");
        }
    }
    Checked {
        v_advection: v.v_advection,
        held,
        trace,
    }
}

/// Largest difference relative to the vector's largest entry.
fn rel(ours: &[f64], theirs: &[f64]) -> f64 {
    let scale = theirs.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    if scale == 0.0 {
        return ours.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
    }
    ours.iter()
        .zip(theirs)
        .fold(0.0_f64, |s, (p, q)| s.max((p - q).abs() / scale))
}

#[test]
fn the_face_velocities_follow_the_frozen_kernel_at_three_faces_and_every_branch(
) {
    let names = ["envelope base", "mid", "core edge"];
    let ctl = FaceControls::mesa_default(8);
    let mut cases = Vec::new();
    for (bits, name) in FACES.iter().zip(names) {
        cases.push((name.to_owned(), face(&FaceInput::from_bits(bits))));
    }
    // The heat-flow blend and the no-heat-flow branch at the mid face.
    for eta in [1.0, 3.0] {
        let mut f = face(&FaceInput::from_bits(&FACES[1]));
        f.state.eta = eta;
        cases.push((format!("mid, eta {eta}"), f));
    }
    for (name, f) in &cases {
        let c = check(name, f, &ctl, true);
        // Settling: hydrogen rises and helium sinks where neither is a
        // trace. Held at these faces only: near the late core edge (model
        // 425, face 1633) hydrogen sinks in both codes, and whether the
        // composition gradient drives it there was not checked.
        if f.comp.x[0] > 1e-3 && f.comp.x[2] > 1e-3 && f.state.eta < 1.0 {
            let v = &c.v_advection;
            assert!(v[2] < 0.0 && v[0] > 0.0, "{name}: settling {v:?}");
        }
        println!(
            "{name}: eta {:.2}; held classes, worst v_total {:.1e}; trace \
             classes against MESA's rounding {:.1e} ({})",
            f.state.eta, c.held[0].0, c.trace.0, NAMES[c.trace.1]
        );
    }
}

#[test]
fn the_face_velocities_follow_the_frozen_kernel_into_caplans_coefficients() {
    // The plasma coupling set by hand at the three faces: the start, the
    // middle and the end of the blend with Stanton & Murillo's
    // coefficients, and Caplan, Bauer & Freeman's alone above it
    // (`diffusion_support.f90:403-425`), and the same faces with
    // `diffusion_use_caplan = .false.`.
    let names = ["envelope base", "mid", "core edge"];
    let mut ctl = FaceControls::mesa_default(8);
    for use_caplan in [true, false] {
        ctl.use_caplan = use_caplan;
        for (bits, name) in FACES.iter().zip(names) {
            for gam in [3.0, 6.5, 10.0, 40.0] {
                let mut f = face(&FaceInput::from_bits(bits));
                f.state.gam = gam;
                let c = check(&format!("{name}, Gamma {gam}"), &f, &ctl, true);
                println!(
                    "{name}, Gamma {gam}, caplan {use_caplan}: held classes, \
                     worst v_total {:.1e}",
                    c.held[0].0
                );
            }
        }
    }
    // The coefficients change the velocities: hydrogen's at the mid face
    // differs by more than 1e-3 between Gamma 3 and 40.
    ctl.use_caplan = true;
    let v = |gam: f64| {
        let mut f = face(&FaceInput::from_bits(&FACES[1]));
        f.state.gam = gam;
        check("mid", &f, &ctl, true).v_advection[0]
    };
    let (lo, hi) = (v(3.0), v(40.0));
    assert!((lo - hi).abs() > 1e-3 * lo.abs(), "{lo:e} {hi:e}");
}

/// The mid face with every trace class (he3, c12 .. mg24) scaled by
/// `10^p` in both cells.
fn mid_face_traces(p: i32) -> Face {
    let mut bits = FACES[1];
    for j in [1usize, 3, 4, 5, 6, 7] {
        for off in [13usize, 21] {
            let x = f64::from_bits(bits[off + j]);
            bits[off + j] = (x * Exact::pow(10.0, f64::from(p))).to_bits();
        }
    }
    face(&FaceInput::from_bits(&bits))
}

#[test]
fn trace_classes_follow_a_50_digit_solve_of_the_same_system() {
    // v_total (cm s^-1) per class at the mid face with the traces scaled
    // by 1e-9 (X 1e-12 to 5e-13), from an `mpmath` solve at 50 digits of
    // the f64 Burgers matrices this test builds, followed by MESA's limits
    // in the same precision. MESA's own solve is off by 2.7e-4 for he3.
    const V50: [f64; 8] = [
        9.543_636_292_998_175e-10,
        -2.362_864_436_125_815_5e-9,
        -2.333_025_788_356_237e-9,
        -1.803_684_730_840_676_6e-9,
        -1.669_790_142_482_479_7e-9,
        -1.668_441_165_398_499e-9,
        -1.586_308_827_568_637_5e-9,
        -1.521_874_523_519_642_4e-9,
    ];
    let ctl = FaceControls::mesa_default(8);
    let f = mid_face_traces(-9);
    let v = face_velocities::<Exact>(
        &particle_masses(),
        &f.comp,
        &f.state,
        &ctl,
        &Paquette::<Exact>::new(),
    )
    .expect("face");
    for i in 0..8 {
        let e = (v.v_total[i] - V50[i]).abs() / V50[i].abs();
        assert!(e <= 1e-13, "{}: {e:e}", NAMES[i]);
    }
}

#[test]
fn a_trace_class_moves_at_a_velocity_independent_of_its_abundance() {
    // The traces scaled by 1e-9 and by 1e-11: X from 3e-12 down to 5e-15,
    // all above MESA's zero. In the trace limit their velocities do not
    // depend on X; at 50 digits he3's changes by 2.5e-8 relative from a
    // scale of 1e-6 to 1e-8, so by about 2.5e-11 here. MESA's own solve is
    // off from the 50-digit one by 1.3e-5 at 1e-8 and 2.8e-3 at 1e-10.
    let ctl = FaceControls::mesa_default(8);
    let a = particle_masses();
    let at = |p: i32| {
        let f = mid_face_traces(p);
        let v = face_velocities::<Exact>(
            &a,
            &f.comp,
            &f.state,
            &ctl,
            &Paquette::<Exact>::new(),
        )
        .expect("face");
        (f, v)
    };
    let ((f9, v9), (f11, v11)) = (at(-9), at(-11));
    for i in [1usize, 3, 4, 5, 6, 7] {
        assert!(
            f11.comp.x[i] > X_ZEROED && f9.comp.x[i] < 1e-10,
            "{}",
            NAMES[i]
        );
        let d = (v9.v_total[i] - v11.v_total[i]).abs() / v11.v_total[i].abs();
        assert!(d <= 1e-10, "{}: {d:e}", NAMES[i]);
    }
}

#[test]
fn a_face_without_diffusion_solves_nothing_and_moves_nothing() {
    // With a temperature of NaN any solve would return NaN or fail; a face
    // with limit coefficient 0 must return zeros before it.
    let ctl = FaceControls::mesa_default(8);
    let a = particle_masses();
    let mut f = mid_face_traces(-6);
    f.state.limit_coeff = 0.0;
    f.state.t = f64::NAN;
    let v = face_velocities::<Exact>(
        &a,
        &f.comp,
        &f.state,
        &ctl,
        &Paquette::<Exact>::new(),
    )
    .expect("face");
    let all = [
        &v.v_advection,
        &v.v_lnp,
        &v.v_lnt,
        &v.v_rad,
        &v.sigma_lnc,
        &v.v_total,
        &v.e_ax,
    ];
    assert!(all.iter().all(|w| w.iter().all(|x| *x == 0.0)));
    assert!(v.e_apr.iter().all(|x| *x == 0.0));
}

/// Directory of the `1.5M_with_diffusion` capture windows (`p1_start`,
/// `p1_mid-ms`, `p1_late`), from `SPYRES_DIFFUSION_CAPTURES`.
const CAPTURES_VAR: &str = "SPYRES_DIFFUSION_CAPTURES";

/// The capture directory. Unset, the test fails, as the project's rule on
/// missing test inputs asks (`SPYRES_REQUIRE_ZERO_SKIPS`, on unless set to
/// `0`); with `SPYRES_REQUIRE_ZERO_SKIPS=0` it says so and is skipped.
fn captures(what: &str) -> Option<String> {
    if let Ok(root) = std::env::var(CAPTURES_VAR) {
        return Some(root);
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{CAPTURES_VAR} unset: {what} cannot be compared; set it to the \
         case's capture directory, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {CAPTURES_VAR} unset, {what} not compared");
    None
}

/// The captured models the face test reads: start, two main-sequence
/// states and the late window.
const WINDOWS: [(&str, u64); 4] = [
    ("p1_start", 1),
    ("p1_mid-ms", 250),
    ("p1_mid-ms", 290),
    ("p1_late", 425),
];

#[test]
#[allow(clippy::too_many_lines)]
fn the_face_velocities_follow_the_frozen_kernel_at_every_face_of_four_captured_models(
) {
    let Some(root) = captures("the faces of the captured models") else {
        return;
    };
    let ctl = FaceControls::mesa_default(8);
    let mut caps: Vec<(String, Capture)> = Vec::new();
    for (window, model) in WINDOWS {
        let dir = Path::new(&root).join(window);
        if !caps.iter().any(|(w, _)| w == window) {
            assert!(
                dir.join("manifest.toml").is_file(),
                "missing capture {}",
                dir.display()
            );
            let cap = Capture::open(&dir).unwrap_or_else(|e| {
                panic!("capture {} does not load: {e}", dir.display())
            });
            caps.push((window.to_owned(), cap));
        }
        let cap = &caps.iter().find(|(w, _)| w == window).unwrap().1;
        let names: Vec<&str> = cap
            .manifest
            .species_names
            .iter()
            .map(String::as_str)
            .collect();
        assert_eq!(names, NAMES, "{}", dir.display());
        let call = cap
            .manifest
            .snapshots
            .iter()
            .filter(|s| s.star == 1 && s.model == model)
            .map(|s| s.call)
            .min()
            .unwrap_or_else(|| {
                panic!("model {model} missing from {}", dir.display())
            });
        let snap = cap.snapshot(1, model, call).expect("snapshot");
        let st = snap.state_with_age(0.0).expect("state");
        let aux = snap.aux().expect("aux");
        let nz = st.dm.len();
        let mass = st.dm.iter().sum::<f64>() + st.inner.m;
        let conv: Vec<bool> =
            (0..nz).map(|k| aux.grad_r[k] > aux.grad_a[k]).collect();
        // The base of the surface convection zone: the first face from the
        // surface with convection above and radiation below.
        let base = (1..nz).find(|&k| conv[k - 1] && !conv[k]).expect("base");
        // MESA solves from four fifths of the way down that zone, counted
        // from the first cell at 1e4 K (element_diffusion.f90:143-193;
        // overshoot moves its start deeper, so this start is shallower).
        // Faces above it are compared and reported, not held.
        let kk = (0..nz).find(|&k| st.ln_t[k] >= Exact::ln(1e4)).unwrap();
        let top = kk + (base - 1 - kk) * 4 / 5;
        let (mut n_base, mut n_ionizing, mut n_above) = (0, 0, 0);
        let mut held = [(0.0_f64, 0_usize, 0_usize); 5];
        let mut trace = (0.0_f64, 0_usize, 0_usize);
        let mut xm = 0.0;
        for k in 1..nz {
            xm += st.dm[k - 1];
            let sp = |c: usize| -> [f64; 8] {
                core::array::from_fn(|s| st.x.get(s, c))
            };
            let r_in = if k + 1 < nz {
                Exact::exp(st.ln_r[k + 1])
            } else {
                st.inner.r
            };
            let inp = FaceInput {
                dm: [st.dm[k - 1], st.dm[k]],
                ln_rho: [st.ln_rho[k - 1], st.ln_rho[k]],
                ln_t: [st.ln_t[k - 1], st.ln_t[k]],
                ln_p: [Exact::ln(aux.p_eos[k - 1]), Exact::ln(aux.p_eos[k])],
                r: [Exact::exp(st.ln_r[k]), Exact::exp(st.ln_r[k - 1]), r_in],
                xm,
                mass,
                x: [sp(k - 1), sp(k)],
            };
            let f = face(&inp);
            let enforce = k >= top;
            let c = check(
                &format!("{window} model {model} face {k}"),
                &f,
                &ctl,
                enforce,
            );
            if !enforce {
                n_above += 1;
                continue;
            }
            for p in 0..5 {
                if c.held[p].0 > held[p].0 {
                    held[p] = (c.held[p].0, k, c.held[p].1);
                }
            }
            if c.trace.0 > trace.0 {
                trace = (c.trace.0, k, c.trace.1);
            }
            if k.abs_diff(base) <= 3 {
                n_base += 1;
            } else if k > base
                && (3..8).any(|j| f.comp.z[j] < f64::from(BASIC_Z[j]) - 0.01)
            {
                n_ionizing += 1;
            }
        }
        let parts: Vec<String> = (0..5)
            .map(|p| {
                format!(
                    "{} {:.1e} ({} face {})",
                    PARTS[p], held[p].0, NAMES[held[p].2], held[p].1
                )
            })
            .collect();
        println!(
            "{window} model {model}: {} faces, {n_above} above MESA's region \
             (compared, not held); CZ base at face {base}, {n_base} faces \
             within 3; {n_ionizing} partly ionized faces below it; held \
             classes worst: {}; trace classes against MESA's rounding {:.1e} \
             ({} face {})",
            nz - 1,
            parts.join(", "),
            trace.0,
            NAMES[trace.2],
            trace.1
        );
        assert!(n_base > 0 && n_ionizing > 0, "{window} model {model}");
    }
}

/// Guards the electric field formula (`operator::electric_field`, MESA's
/// CGS solve, `diffusion_support.f90:151-160`) against physics: in a
/// strongly degenerate plasma of one ion species (a trace of a second
/// class), hydrostatic and with no temperature or composition gradient,
/// the ions' weight is carried by the field, `e E / (amu g) = A / Z`.
/// Checked to MESA's own window in `wd_diffusion` (1.95 to 2.05 for
/// `A / Z = 2`), scaled to each species' `A / Z`.
#[test]
fn a_degenerate_single_ion_plasma_holds_its_ions_by_a_field_of_a_over_z() {
    use spyres_next_star::element_diffusion::operator::{
        e_over_amu_g, electric_field,
    };
    use spyres_next_star::element_diffusion::{face_composition, FaceState};
    // c12, o16 and ne22 (A / Z = 2.2) each with a 1e-10 trace of the next.
    let mut misses = Vec::new();
    for (a_main, z_main) in [(12.0, 6.0), (16.0, 8.0), (22.0, 10.0)] {
        let a = [a_main, 4.0, M_ELECTRON / AMU];
        let x = [1.0 - 1e-10, 1e-10];
        let z = [z_main, 2.0];
        let cell = CellComposition::new(&x, &z, &a);
        // Non-relativistic degenerate electrons, P = K (rho / mu_e)^(5/3),
        // in hydrostatic equilibrium at the face: d ln rho / dr = d ln P
        // / dr / (5/3) = -(rho g / P) * 3/5.
        let (rho, t, grav) = (1.0e5, 1.0e6, 1.0e8);
        let mu_e = a_main / z_main;
        let p = 1.0036e13 * Exact::pow(rho / mu_e, 5.0 / 3.0);
        let dln_rho_dr = -(rho * grav / p) * 0.6;
        let comp = face_composition(&cell, &cell, &a, 0.5, 1.0, dln_rho_dr);
        // Degeneracy at the Fermi energy, plasma coupling of the ions.
        let xf = 1.0088e-2 * Exact::pow(rho / mu_e, 1.0 / 3.0);
        let e_fermi = (Exact::sqrt(1.0 + xf * xf) - 1.0) * 8.187_104e-7;
        let n_i = rho / (a_main * AMU);
        let a_ion = Exact::pow(3.0 / (4.0 * PI * n_i), 1.0 / 3.0);
        let state = FaceState {
            t,
            rho,
            eta: e_fermi / (BOLTZM * t),
            grav,
            dln_t_dr: 0.0,
            limit_coeff: 1.0,
            xm: 1e30,
            dr: 1e5,
            dt: 1e10,
            gam: z_main * z_main * Q_ELECTRON * Q_ELECTRON
                / (a_ion * BOLTZM * t),
        };
        let ctl = FaceControls::mesa_default(2);
        let v = face_velocities::<Exact>(
            &a,
            &comp,
            &state,
            &ctl,
            &Paquette::<Exact>::new(),
        )
        .expect("face");
        let ratio = e_over_amu_g(electric_field(&comp, &state, &v), grav);
        let want = a_main / z_main;
        eprintln!("A {a_main} Z {z_main}: eE/(amu g) {ratio}, A/Z {want}");
        if (ratio / want - 1.0).abs() > 0.025 {
            misses.push(format!("A {a_main}: {ratio} against {want}"));
        }
    }
    assert!(misses.is_empty(), "{misses:?}");
}
