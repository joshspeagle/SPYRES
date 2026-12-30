// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared by the element-diffusion operator's tests
//! (`tests/diffusion_operator.rs`) and its study
//! (`examples/diffusion_operator_study.rs`): captured states of
//! `1.5M_with_diffusion`, MESA's region, the frozen engine's
//! `do_solve_diffusion` on the same column, our column, the converged
//! reference and the registered metrics (`#2225`).
#![allow(
    dead_code,
    unused_imports,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::manual_midpoint,
    clippy::range_plus_one
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use spyres_chem::NuclideCatalog;
use spyres_eos::{I_ETA, I_LN_FREE_E};
use spyres_next_capture::Capture;
use spyres_next_eos::FastEos;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{AMU, G, M_ELECTRON, PI, YEAR};
use spyres_next_star::element_diffusion::operator::{
    advance, assemble, class_masses, face_coefficients, linearise, step,
    Column, FaceCoefficients, Linear, StepControls,
};
use spyres_next_star::element_diffusion::{FaceControls, Paquette};
use spyres_star::controls::diffusion::DiffusionControls;
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::diffusion::diffusion::{
    do_solve_diffusion_with_stats, set_diffusion_classes, SolveDiffusionInput,
    SolveDiffusionOutput, SolveDiffusionStats,
};
use spyres_star::diffusion::procs::get_limit_coeffs;

pub const CAPTURES_VAR: &str = "SPYRES_DIFFUSION_CAPTURES";

/// The capture directory. Unset, the test fails, as the project's rule on
/// missing test inputs asks (`SPYRES_REQUIRE_ZERO_SKIPS`, on unless set to
/// `0`); with `SPYRES_REQUIRE_ZERO_SKIPS=0` it says so and is skipped.
pub fn captures(what: &str) -> Option<String> {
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
pub const NAMES: [&str; 8] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
pub const BASIC_A: [f64; 8] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];
pub const BASIC_Z: [f64; 8] = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];
/// Boltzmann constant (erg K^-1), electron charge (esu), Avogadro.
pub const KERG: f64 = spyres_const::BOLTZM;
pub const QE: f64 = spyres_const::QE;
pub const AVO: f64 = spyres_const::AVO;

pub fn eos() -> &'static FastEos {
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

/// A captured star with everything both operators read, surface first.
pub struct Star {
    pub nz: usize,
    pub xa: Vec<f64>,
    pub dm: Vec<f64>,
    pub dm_bar: Vec<f64>,
    pub t: Vec<f64>,
    pub ln_t: Vec<f64>,
    pub rho: Vec<f64>,
    pub ln_rho: Vec<f64>,
    pub r: Vec<f64>,
    pub r_mid: Vec<f64>,
    pub r_center: f64,
    pub grav: Vec<f64>,
    pub abar: Vec<f64>,
    pub free_e: Vec<f64>,
    pub eta: Vec<f64>,
    pub gam: Vec<f64>,
    pub dlnp_dm: Vec<f64>,
    pub dlnt_dm: Vec<f64>,
    pub dlnrho_dm: Vec<f64>,
    pub mixed: Vec<bool>,
    pub dq: Vec<f64>,
    /// The captured step (s).
    pub dt: f64,
    /// Mass inside each face (g).
    pub m_face: Vec<f64>,
}

#[allow(clippy::too_many_lines)]
pub fn load(root: &str, window: &str, model: u64) -> Star {
    let dir = Path::new(root).join(window);
    let cap = Capture::open(&dir)
        .unwrap_or_else(|e| panic!("capture {}: {e}", dir.display()));
    let entry = cap
        .manifest
        .snapshots
        .iter()
        .filter(|s| s.star == 1 && s.model == model)
        .min_by_key(|s| s.call)
        .unwrap_or_else(|| panic!("model {model} not in {}", dir.display()));
    let (call, dt_cap) = (entry.call, entry.dt_s);
    let snap = cap.snapshot(1, model, call).expect("snapshot");
    let st = snap.state_with_age(0.0).expect("state");
    let aux = snap.aux().expect("aux");
    let nz = st.dm.len();
    let xa: Vec<f64> = (0..nz)
        .flat_map(|k| (0..8).map(move |s| (k, s)))
        .map(|(k, s)| st.x.get(s, k))
        .collect();
    let dm = st.dm.clone();
    let mass = dm.iter().sum::<f64>() + st.inner.m;
    let t: Vec<f64> = st.ln_t.iter().map(|&v| Exact::exp(v)).collect();
    let rho: Vec<f64> = st.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let r: Vec<f64> = st.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    let r_center = st.inner.r;
    let r_mid: Vec<f64> = (0..nz)
        .map(|k| {
            let ri = if k + 1 < nz { r[k + 1] } else { r_center };
            Exact::pow(0.5 * (r[k] * r[k] * r[k] + ri * ri * ri), 1.0 / 3.0)
        })
        .collect();
    let mut m_face = vec![0.0; nz];
    let mut acc = mass;
    for k in 0..nz {
        m_face[k] = acc;
        acc -= dm[k];
    }
    let grav: Vec<f64> =
        (0..nz).map(|k| G * m_face[k] / (r[k] * r[k])).collect();
    let mut dm_bar = vec![0.0; nz];
    dm_bar[0] = 0.5 * dm[0];
    for k in 1..nz {
        dm_bar[k] = 0.5 * (dm[k - 1] + dm[k]);
    }
    dm_bar[nz - 1] += 0.5 * dm[nz - 1];
    let mut abar = vec![0.0; nz];
    let mut free_e = vec![0.0; nz];
    let mut eta = vec![0.0; nz];
    let mut gam = vec![0.0; nz];
    for k in 0..nz {
        let x = &xa[k * 8..(k + 1) * 8];
        let ya: f64 = (0..8).map(|j| x[j] / BASIC_A[j]).sum();
        abar[k] = 1.0 / ya;
        let zbar = abar[k]
            * (0..8).map(|j| BASIC_Z[j] * x[j] / BASIC_A[j]).sum::<f64>();
        let z53bar = abar[k]
            * (0..8)
                .map(|j| Exact::pow(BASIC_Z[j], 5.0 / 3.0) * x[j] / BASIC_A[j])
                .sum::<f64>();
        let res = eos()
            .eval_zone(st.ln_rho[k], st.ln_t[k], x, k)
            .expect("EOS");
        free_e[k] = Exact::exp(res.res[I_LN_FREE_E]);
        eta[k] = res.res[I_ETA];
        gam[k] = z53bar
            * QE
            * QE
            * Exact::pow(
                4.0 / 3.0 * PI * AVO * rho[k] * zbar / abar[k],
                1.0 / 3.0,
            )
            / (KERG * t[k]);
    }
    let mut dlnp_dm = vec![0.0; nz];
    let mut dlnt_dm = vec![0.0; nz];
    let mut dlnrho_dm = vec![0.0; nz];
    for k in 1..nz {
        let area = 4.0 * PI * r[k] * r[k];
        let p_face = 0.5 * (aux.p_eos[k] + aux.p_eos[k - 1]);
        dlnp_dm[k] = -grav[k] / (area * p_face);
        dlnt_dm[k] = aux.grad_t[k] * dlnp_dm[k];
        let alfa = dm[k - 1] / (dm[k] + dm[k - 1]);
        let chi_t = alfa * aux.chi_t[k] + (1.0 - alfa) * aux.chi_t[k - 1];
        let chi_rho = alfa * aux.chi_rho[k] + (1.0 - alfa) * aux.chi_rho[k - 1];
        dlnrho_dm[k] = (1.0 - chi_t * aux.grad_t[k]) / chi_rho * dlnp_dm[k];
    }
    let mixed = (0..nz).map(|k| aux.grad_r[k] > aux.grad_a[k]).collect();
    let dq = dm.iter().map(|d| d / (mass - st.inner.m)).collect();
    Star {
        nz,
        xa,
        dm,
        dm_bar,
        t,
        ln_t: st.ln_t.clone(),
        rho,
        ln_rho: st.ln_rho.clone(),
        r,
        r_mid,
        r_center,
        grav,
        abar,
        free_e,
        eta,
        gam,
        dlnp_dm,
        dlnt_dm,
        dlnrho_dm,
        mixed,
        dq,
        dt: dt_cap,
        m_face,
    }
}

pub fn maxloc(x: &[f64]) -> usize {
    let mut b = 0;
    for j in 1..x.len() {
        if x[j] > x[b] {
            b = j;
        }
    }
    b
}

/// MESA's region (`element_diffusion.f90:144-219`) with a cell mixed
/// (`D_mix` above `D_mix_ignore_diffusion`) where `grad_r > grad_a`.
pub fn region(s: &Star, c: &DiffusionControls) -> (usize, usize) {
    let nz = s.nz;
    let mut nzlo = 0;
    let mut k = 0;
    while s.t[k] < c.diffusion_min_t_at_surface {
        k += 1;
        nzlo = k;
    }
    let mut dqsum: f64 = s.dq[..=nzlo].iter().sum();
    k = nzlo;
    while dqsum < c.diffusion_min_dq_ratio_at_surface * s.dq[k + 1] {
        k += 1;
        dqsum += s.dq[k];
        nzlo = k;
    }
    let mut dqsum: f64 = s.dq[..=nzlo].iter().sum();
    k = nzlo;
    while dqsum < c.diffusion_min_dq_at_surface {
        k += 1;
        if maxloc(&s.xa[k * 8..(k + 1) * 8])
            != maxloc(&s.xa[(k - 1) * 8..k * 8])
        {
            break;
        }
        dqsum += s.dq[k];
        nzlo = k;
    }
    if s.mixed[nzlo] {
        let kk = nzlo;
        for k in nzlo..nz - 1 {
            if maxloc(&s.xa[k * 8..(k + 1) * 8])
                != maxloc(&s.xa[(k - 1) * 8..k * 8])
                || !s.mixed[k + 1]
            {
                nzlo = k;
                break;
            }
        }
        nzlo = kk + (nzlo - kk) * 4 / 5;
    }
    let mut nzhi = nz - 1;
    if s.mixed[nzhi] {
        for k in (1..nz).rev() {
            if !s.mixed[k - 1] {
                nzhi = k;
                break;
            }
        }
        nzhi = (3 * nzhi + (nz - 1)) / 4;
    }
    (nzlo, nzhi)
}

/// The case's controls: MESA's defaults, its classes,
/// `D_mix_ignore_diffusion` 1e2 and the isolve solver.
pub fn controls() -> DiffusionControls {
    DiffusionControls {
        d_mix_ignore_diffusion: 1e2,
        diffusion_num_classes: 8,
        diffusion_class_representative: [
            "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect(),
        diffusion_class_a_max: vec![
            2.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 10000.0,
        ],
        diffusion_use_isolve: true,
        ..DiffusionControls::default()
    }
}

/// One frozen run over `dt`: the species after, the classes before and
/// after, the typical charges, and the stats.
pub struct FrozenRun {
    /// Every cell's mass fractions after the call, `(nz, 8)` cell-major
    /// (MESA's `s% xa` after `do_solve_diffusion`).
    pub xa_after: Vec<f64>,
    pub x_init: Vec<f64>,
    pub x_final: Vec<f64>,
    pub charge: Vec<f64>,
    pub stats: SolveDiffusionStats,
}

#[allow(clippy::too_many_lines)]
pub fn frozen_run(
    s: &Star,
    c: &DiffusionControls,
    lo: usize,
    hi: usize,
    dt: f64,
    tol_scale: f64,
) -> FrozenRun {
    let nz = s.nz;
    let nc = 8;
    let class =
        set_diffusion_classes(nc, &BASIC_A, &c.diffusion_class_a_max, false);
    let class_a: Vec<f64> = BASIC_A.to_vec();
    let class_z: Vec<usize> = BASIC_Z.iter().map(|&z| z as usize).collect();
    let phase = vec![0.0; nz];
    let op = OpMonoControls::default();
    let factor = vec![1.0; nc];
    let inp = SolveDiffusionInput {
        nz,
        species: 8,
        nc,
        class: &class,
        class_a: &class_a,
        class_z: &class_z,
        has_h1: true,
        has_he4: true,
        abar: &s.abar,
        free_e: &s.free_e,
        dm_bar_in: &s.dm_bar,
        dm_in: &s.dm,
        t: &s.t,
        ln_t: &s.ln_t,
        rho: &s.rho,
        lnd: &s.ln_rho,
        r_mid: &s.r_mid,
        r_face_in: &s.r,
        dln_p_dm_face: &s.dlnp_dm,
        dln_t_dm_face: &s.dlnt_dm,
        dln_rho_dm_face: &s.dlnrho_dm,
        grav: &s.grav,
        eta: &s.eta,
        gamma: &s.gam,
        phase: &phase,
        r_center: s.r_center,
        star_dt: dt,
        total_time: dt,
        pure_coulomb: c.diffusion_use_iben_macdonald,
        diffusion_use_paquette: c.diffusion_use_paquette,
        diffusion_use_caplan: c.diffusion_use_caplan,
        diffusion_use_cgs_solver: c.diffusion_use_cgs_solver,
        cgs_thermal_diffusion_eta_full_on: c.cgs_thermal_diffusion_eta_full_on,
        cgs_thermal_diffusion_eta_full_off: c
            .cgs_thermal_diffusion_eta_full_off,
        dt_div_timescale: c.diffusion_dt_div_timescale,
        min_num_substeps: c.diffusion_min_num_substeps,
        max_steps: 500,
        max_iters_total: 600,
        max_iters_per_substep: c.diffusion_max_iters_per_substep,
        max_retries_per_substep: c.diffusion_max_retries_per_substep,
        calculate_ionization: true,
        nsmooth_typical_charge: c.diffusion_nsmooth_typical_charge,
        min_t_for_radaccel: c.diffusion_min_t_for_radaccel,
        max_t_for_radaccel: c.diffusion_max_t_for_radaccel,
        op_mono: &op,
        v_advection_max: c.diffusion_v_max,
        diffusion_vlimit: c.diffusion_vlimit,
        diffusion_vlimit_dm_full_on: c.diffusion_vlimit_dm_full_on,
        diffusion_vlimit_dm_full_off: c.diffusion_vlimit_dm_full_off,
        diffusion_ad_dm_full_on: c.diffusion_ad_dm_full_on,
        diffusion_ad_dm_full_off: c.diffusion_ad_dm_full_off,
        diffusion_ad_boost_factor: c.diffusion_ad_boost_factor,
        diffusion_sig_factor: c.diffusion_sig_factor,
        diffusion_gt_factor: c.diffusion_gt_factor,
        upwind_limit: c.diffusion_upwind_abs_v_limit,
        gamma_full_on: c.diffusion_gamma_full_on,
        gamma_full_off: c.diffusion_gamma_full_off,
        t_full_on: c.diffusion_t_full_on,
        t_full_off: c.diffusion_t_full_off,
        min_x_hard_limit: c.diffusion_min_x_hard_limit,
        x_total_atol: c.diffusion_x_total_atol,
        x_total_rtol: c.diffusion_x_total_rtol,
        tol_correction_max: c.diffusion_tol_correction_max,
        tol_correction_norm: c.diffusion_tol_correction_norm,
        diffusion_factor: &factor,
        use_other_diffusion_factor: false,
        extra_diffusion_factor: None,
        use_isolve: true,
        rtol_for_isolve: c.diffusion_rtol_for_isolve * tol_scale,
        atol_for_isolve: c.diffusion_atol_for_isolve * tol_scale,
        maxsteps_for_isolve: 100_000,
        isolve_solver_name: &c.diffusion_isolve_solver,
        nzlo_in: lo,
        nzhi_in: hi,
        op_mono_rad: None,
    };
    let mut xa = s.xa.clone();
    let mut charge = vec![0.0; nz * nc];
    let mut x_init = vec![0.0; nz * nc];
    let mut x_final = vec![0.0; nz * nc];
    let z = || vec![0.0; nz * nc];
    let (
        mut d_self,
        mut v_adv,
        mut v_tot,
        mut vlnp,
        mut vlnt,
        mut v_rad,
        mut g_rad,
    ) = (z(), z(), z(), z(), z(), z(), z());
    let (mut e_f, mut g_f) = (vec![0.0; nz], vec![0.0; nz]);
    let mut out = SolveDiffusionOutput {
        typical_charge: &mut charge,
        xa: &mut xa,
        x_init: &mut x_init,
        x_final: &mut x_final,
        d_self_face: &mut d_self,
        v_advection_face: &mut v_adv,
        v_total_face: &mut v_tot,
        vln_p_face: &mut vlnp,
        vln_t_face: &mut vlnt,
        v_rad_face: &mut v_rad,
        g_rad_face: &mut g_rad,
        e_field_face: &mut e_f,
        g_field_face: &mut g_f,
    };
    let (res, _) = do_solve_diffusion_with_stats(&inp, &mut out);
    let stats = res.expect("frozen diffusion");
    FrozenRun {
        xa_after: xa,
        x_init,
        x_final,
        charge,
        stats,
    }
}

/// Our column over the frozen run's region: cells `lo..=hi` with the
/// surface cells `0..=lo` merged into the first, as MESA's solve does.
pub fn column(
    s: &Star,
    c: &DiffusionControls,
    lo: usize,
    hi: usize,
    fr: &FrozenRun,
    dt: f64,
) -> Column {
    let n = hi - lo + 1;
    let nc = 8;
    let mut dm: Vec<f64> = s.dm[lo..=hi].to_vec();
    dm[0] = s.dm[..=lo].iter().sum();
    let mut dm_bar: Vec<f64> = s.dm_bar[lo..=hi].to_vec();
    dm_bar[1] = 0.5 * (dm[0] + dm[1]);
    let mut xm = vec![0.0; n];
    for k in 1..n {
        xm[k] = xm[k - 1] + dm[k - 1];
    }
    let mut limit = vec![0.0; s.nz];
    let phase = vec![0.0; s.nz];
    let hi_l = get_limit_coeffs(
        lo,
        hi,
        c.diffusion_gamma_full_on,
        c.diffusion_gamma_full_off,
        c.diffusion_t_full_on,
        c.diffusion_t_full_off,
        &s.gam,
        &s.t,
        &phase,
        &mut limit,
    );
    assert_eq!(hi_l, hi, "limit coefficients cut the region");
    let mut a = BASIC_A.to_vec();
    a.push(M_ELECTRON / AMU);
    let mut r_face = s.r[lo..=hi].to_vec();
    r_face[0] = s.r[0];
    Column {
        a,
        dm,
        dm_bar,
        alfa: (0..n)
            .map(|k| {
                if k == 0 {
                    1.0
                } else {
                    s.dm[lo + k - 1] / (s.dm[lo + k] + s.dm[lo + k - 1])
                }
            })
            .collect(),
        t: s.t[lo..=hi].to_vec(),
        rho: s.rho[lo..=hi].to_vec(),
        eta: s.eta[lo..=hi].to_vec(),
        gam: s.gam[lo..=hi].to_vec(),
        r_face,
        r_mid: s.r_mid[lo..=hi].to_vec(),
        dlnp_dm: s.dlnp_dm[lo..=hi].to_vec(),
        dlnt_dm: s.dlnt_dm[lo..=hi].to_vec(),
        dlnrho_dm: s.dlnrho_dm[lo..=hi].to_vec(),
        grav: s.grav[lo..=hi].to_vec(),
        limit_coeff: limit[lo..=hi].to_vec(),
        xm,
        charge: fr.charge[lo * nc..(hi + 1) * nc].to_vec(),
        star_dt: dt,
        ad_dm_full_on: -1.0,
        ad_dm_full_off: -1.0,
        ad_boost_factor: 0.0,
        upwind_abs_v_limit: 1.0e99,
        rad_accel: Vec::new(),
    }
}

/// Registered metric 1: per class, the largest error of the change
/// relative to `max(|dX_ref|, 1e-3 max_k |dX_ref|)`, over
/// cells with X >= 1e-10; with its cell and X.
pub fn metric(
    x0: &[f64],
    ours: &[f64],
    refx: &[f64],
    nc: usize,
) -> Vec<(f64, usize, f64)> {
    let n = x0.len() / nc;
    (0..nc)
        .map(|i| {
            let big = (0..n)
                .map(|k| (refx[k * nc + i] - x0[k * nc + i]).abs())
                .fold(0.0_f64, f64::max);
            let mut w = (0.0, 0, 0.0);
            for k in 0..n {
                let x = x0[k * nc + i];
                if x < 1e-10 {
                    continue;
                }
                let dr = refx[k * nc + i] - x;
                let d_o = ours[k * nc + i] - x;
                let e = (d_o - dr).abs() / dr.abs().max(1e-3 * big);
                if e > w.0 {
                    w = (e, k, x);
                }
            }
            w
        })
        .collect()
}

/// The states compared, each at its captured step, with the model before
/// it where the capture holds one (for the coefficients of the previous
/// call).
pub const STATES: [(&str, u64, Option<u64>); 6] = [
    ("p1_start", 1, None),
    ("p1_start", 2, Some(1)),
    ("p1_mid-ms", 250, None),
    ("p1_mid-ms", 251, Some(250)),
    ("p1_mid-ms", 290, None),
    ("p1_late", 425, Some(424)),
];

/// Per class: metric 1 against `refx`, and the error over the class's
/// largest change in the region at the worst cell (adoption mark b).
pub fn mark_b(x0: &[f64], ours: &[f64], refx: &[f64], nc: usize) -> Vec<f64> {
    let n = x0.len() / nc;
    (0..nc)
        .map(|i| {
            let big = (0..n)
                .map(|k| (refx[k * nc + i] - x0[k * nc + i]).abs())
                .fold(0.0_f64, f64::max);
            (0..n)
                .map(|k| (ours[k * nc + i] - refx[k * nc + i]).abs() / big)
                .fold(0.0_f64, f64::max)
        })
        .collect()
}

pub fn worst(m: &[(f64, usize, f64)]) -> f64 {
    m.iter().map(|w| w.0).fold(0.0, f64::max)
}

pub fn fmt_v(v: &[f64]) -> String {
    v.iter()
        .zip(NAMES)
        .map(|(e, n)| format!("{n} {e:.1e}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The previous call's face coefficients mapped onto this column's faces
/// by the mass inside each face, linear between the two nearest previous
/// faces; `None` where the previous faces bracketing a face are more than
/// twice its neighbouring cell's mass apart (a face that moved by more
/// than a cell) or the face lies outside the previous column.
pub fn remapped(
    prev: &[f64],
    m_prev: &[f64],
    m_now: &[f64],
    dm_now: &[f64],
    width: usize,
) -> Vec<Option<Vec<f64>>> {
    // m_prev decreases inward (surface first).
    (0..m_now.len())
        .map(|k| {
            if k == 0 {
                return None;
            }
            let m = m_now[k];
            let j = (1..m_prev.len()).find(|&j| m_prev[j] <= m)?;
            if j < 2 {
                return None;
            }
            let (ma, mb) = (m_prev[j - 1], m_prev[j]);
            if ma - mb > 2.0 * dm_now[k].min(dm_now[k - 1]) {
                return None;
            }
            let w = (m - mb) / (ma - mb);
            Some(
                (0..width)
                    .map(|q| {
                        w * prev[(j - 1) * width + q]
                            + (1.0 - w) * prev[j * width + q]
                    })
                    .collect(),
            )
        })
        .collect()
}

pub fn fmt(m: &[(f64, usize, f64)]) -> String {
    m.iter()
        .zip(NAMES)
        .map(|((e, k, x), n)| format!("{n} {e:.1e} (cell {k}, X {x:.0e})"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The converged reference over `dt` (s): MESA's spatial operator
/// re-linearised in `calls` equal calls of 2 substeps each.
pub fn converged(
    col: &Arc<Column>,
    x0: &[f64],
    dt: f64,
    ctl: &Arc<FaceControls>,
    pq: &Paquette<Exact>,
    calls: usize,
) -> Vec<f64> {
    let mut x = x0.to_vec();
    for _ in 0..calls {
        let lin = linearise::<Exact, _>(col, &x, ctl, pq).expect("linearise");
        #[allow(clippy::cast_precision_loss)]
        advance(&lin, &mut x, dt / calls as f64, 2).expect("advance");
    }
    x
}

/// The reference of the registered marks: the (128, 256)-call
/// extrapolation `2 x_256 - x_128`.
pub fn reference(
    col: &Arc<Column>,
    x0: &[f64],
    dt: f64,
    ctl: &Arc<FaceControls>,
    pq: &Paquette<Exact>,
) -> Vec<f64> {
    let (c128, c256) = (
        converged(col, x0, dt, ctl, pq, 128),
        converged(col, x0, dt, ctl, pq, 256),
    );
    c256.iter().zip(&c128).map(|(a, b)| 2.0 * a - b).collect()
}

/// A captured state ready for both operators: the star, MESA's region,
/// MESA's run, the start and MESA's result over the region, and our
/// column.
pub struct Case {
    pub s: Star,
    pub lo: usize,
    pub hi: usize,
    pub mesa: FrozenRun,
    pub x0: Vec<f64>,
    pub xmesa: Vec<f64>,
    pub col: Arc<Column>,
}

/// Loads `model` of `window` and runs MESA's operator over its captured
/// step.
pub fn case(root: &str, window: &str, model: u64) -> Case {
    let c = controls();
    let nc = 8;
    let s = load(root, window, model);
    let (lo, hi) = region(&s, &c);
    let mesa = frozen_run(&s, &c, lo, hi, s.dt, 1.0);
    let x0 = mesa.x_init[lo * nc..(hi + 1) * nc].to_vec();
    let xmesa = mesa.x_final[lo * nc..(hi + 1) * nc].to_vec();
    let col = Arc::new(column(&s, &c, lo, hi, &mesa, s.dt));
    Case {
        s,
        lo,
        hi,
        mesa,
        x0,
        xmesa,
        col,
    }
}
