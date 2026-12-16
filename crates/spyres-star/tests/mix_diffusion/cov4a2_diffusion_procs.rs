// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted integration tests for uncovered branches in `diffusion::procs`:
//! `smooth_x`, `fix_single_point_extremes`, `fix_negative_masses`,
//! `fix_species_conservation`, `get1_dx_dm`, `redistribute_mass`, `fixup`,
//! `get_limit_coeffs`, `set1_g_rad_hu`, `calc_g_rad_hu`,
//! `update_rad_accel_face`, `setup_struct_info`,
//! `setup_struct_info_with_radaccel`, and `set_new_xa`.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::OnceLock;

use spyres_const::{PI, PI4};
use spyres_kap::op_mono::op4stars::{idx3, idx4, imesh, Op4Stars};
use spyres_math::{cos, exp10, log, sin};
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::diffusion::procs::{
    calc_g_rad_hu, fix_negative_masses, fix_single_point_extremes,
    fix_species_conservation, fixup, get1_dx_dm, get_limit_coeffs,
    redistribute_mass, set1_g_rad_hu, set_new_xa, setup_struct_info,
    setup_struct_info_with_radaccel, smooth_x, update_rad_accel_face,
    RadAccelHu, LOG10_G_RAD_UNSET_BITS,
};
use spyres_star::diffusion::unwired::RadAccelMombarg;
use spyres_star::StarError;

fn to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("usize value fits in u32"))
}

fn to_f32(n: usize) -> f32 {
    f32::from(u16::try_from(n).expect("usize value fits in u16"))
}

fn to_i32(n: usize) -> i32 {
    i32::try_from(n).expect("usize value fits in i32")
}

fn assert_close(label: &str, got: f64, want: f64, rtol: f64, atol: f64) {
    let diff = (got - want).abs();
    let scale = atol.max(rtol * want.abs().max(got.abs()));
    assert!(
        diff <= scale,
        "{label}: got={got:.16e}, want={want:.16e}, diff={diff:.3e} > tol={scale:.3e}"
    );
}

fn op_mono_js(ilab: i32) -> i32 {
    const JS: [i32; 181] = [
        14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 18, 19, 22, 23, 26, 27,
        30, 31, 34, 34, 34, 34, 36, 36, 36, 36, 36, 36, 38, 38, 38, 38, 38, 39,
        40, 40, 40, 40, 40, 41, 42, 42, 42, 42, 42, 43, 44, 44, 44, 44, 44, 45,
        46, 46, 46, 46, 46, 47, 48, 48, 48, 48, 48, 49, 50, 50, 50, 50, 52, 52,
        52, 52, 52, 52, 54, 54, 54, 54, 54, 54, 56, 56, 56, 56, 56, 56, 58, 58,
        58, 58, 58, 58, 60, 60, 60, 60, 60, 60, 62, 62, 62, 62, 62, 63, 64, 64,
        64, 64, 64, 65, 66, 66, 66, 66, 66, 67, 68, 68, 68, 68, 68, 69, 70, 70,
        70, 70, 70, 71, 72, 72, 72, 72, 72, 73, 74, 74, 74, 74, 76, 76, 76, 76,
        76, 76, 78, 78, 78, 78, 78, 78, 80, 80, 80, 80, 80, 80, 82, 82, 82, 82,
        82, 82, 84, 84, 84, 84, 84, 84, 86, 86, 86, 86, 86, 87, 88, 88, 88, 88,
        88,
    ];
    let idx = usize::try_from(ilab - 140).expect("ilab >= 140");
    JS[idx]
}

fn populate_op_mesh(op: &mut Op4Stars, ntot: usize) {
    op.ite1 = 140;
    op.ite2 = 320;
    op.ite3 = 2;
    op.jne3 = 2;
    op.ntotp = to_i32(ntot);
    op.nc = 100;
    op.nf = to_i32(ntot);
    op.ntotv = to_i32(ntot);
    let mut u_val = 0.0732_f32;
    let step = 1.028_598_f32;
    for (um_slot, se_slot) in
        op.umesh.iter_mut().zip(op.semesh.iter_mut()).take(ntot)
    {
        *um_slot = u_val;
        *se_slot = u_val / (1.0_f32 + u_val);
        u_val *= step;
    }
    op.dv = 0.028_196_4_f32;
    op.dv1 = op.dv;
    op.umin = op.umesh[0];
    op.umax = op.umesh[ntot - 1];
    imesh(op).expect("synthetic imesh");
}

fn populate_op_tables(op: &mut Op4Stars) {
    for (itt_idx, (jn1_slot, jn2_slot)) in
        op.jn1.iter_mut().zip(op.jn2.iter_mut()).enumerate()
    {
        let ilab = op.ite1 + 2 * to_i32(itt_idx);
        let mut jlo = op_mono_js(ilab);
        if jlo % 2 != 0 {
            jlo += 1;
        }
        *jn1_slot = jlo;
        *jn2_slot = jlo + 48;
    }
    op.int.fill(1);
    let kz = [
        1_i32, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24, 25, 26, 28,
    ];
    for itt in 25..=45_usize {
        let te_lab = usize::try_from(op.ite1).expect("ite1") + 2 * (itt - 1);
        let flt_val = 0.025_f32 * to_f32(te_lab);
        for jnn in 1..=25_usize {
            let jn_base = usize::try_from(op.jn1[itt - 1]).expect("jn1 >= 0");
            let flne = 0.25_f32 * to_f32(jn_base + 2 * (jnn - 1));
            for (n_idx, &atom_z) in kz.iter().enumerate() {
                let n = n_idx + 1;
                let idx = idx3(n, itt, jnn);
                let zf = f32::from(i16::try_from(atom_z).expect("z fits i16"));
                op.epatom[idx] = zf
                    .min(0.8_f32 * zf + 0.05_f32 * flt_val - 0.002_f32 * flne);
                let ne1 = (atom_z - 3).max(-1);
                let ne2 = (atom_z - 1).min(28);
                op.ne1p[idx] = ne1;
                op.ne2p[idx] = ne2;
                let count =
                    f32::from(i16::try_from(ne2 - ne1 + 1).expect("span"));
                let weight = 1.0_f32 / count;
                for ne in ne1..=ne2 {
                    op.fionp[idx4(ne, n, itt, jnn)] = weight;
                }
                let kp_cross =
                    ((n_idx * 7 + (itt - 25) * 13 + (jnn - 1) * 5) % 400) * 10;
                op.kp2[idx] = to_i32(kp_cross);
                let kp_rad = ((n_idx * 3 + (itt - 25) + (jnn - 1)) % 300) * 5;
                op.kp3[idx] = to_i32(kp_rad);
                op.npp[idx] = 4;
            }
        }
    }
}

fn populate_op_cross_sections(op: &mut Op4Stars, ntot: usize) {
    for (k1, slot) in op.yy2.iter_mut().enumerate() {
        let wave_arg = 0.03 * to_f64(k1 + 1);
        let osc = if sin(wave_arg) >= 0.0 {
            1.25_f32
        } else {
            0.75_f32
        };
        let ramp = 0.001_f32 * to_f32((k1 + 1) % 250);
        *slot = 2.0_f32 * (osc + ramp);
    }
    let ntot_i32 = to_i32(ntot);
    for (k, (nx_chunk, yx_chunk)) in op
        .nx
        .as_chunks_mut::<5>()
        .0
        .iter_mut()
        .zip(op.yx.as_chunks_mut::<5>().0.iter_mut())
        .enumerate()
        .take(301)
    {
        nx_chunk[0] = 1;
        nx_chunk[1] = 60;
        nx_chunk[2] = 130;
        nx_chunk[3] = ntot_i32;
        let factor = 1.0_f32 + 0.01_f32 * to_f32(k);
        yx_chunk[0] = 0.5_f32 * factor;
        yx_chunk[1] = factor;
        yx_chunk[2] = 0.75_f32 * factor;
        yx_chunk[3] = 0.25_f32 * factor;
    }
}

fn synth_op4() -> &'static Op4Stars {
    static OP4: OnceLock<Op4Stars> = OnceLock::new();
    OP4.get_or_init(|| {
        let ntot = 200_usize;
        let mut op =
            Op4Stars::with_table_sizes(Path::new("synth_op"), 12_000, 3_000);
        populate_op_mesh(&mut op, ntot);
        populate_op_tables(&mut op);
        populate_op_cross_sections(&mut op, ntot);
        op
    })
}

struct DiffGrid {
    nz: usize,
    nc: usize,
    m: usize,
    nzlo: usize,
    nzhi: usize,
    cell_dm: Vec<f64>,
    ln_t: Vec<f64>,
    sum_mass: Vec<f64>,
    mass: Vec<f64>,
    x: Vec<f64>,
    dx_dm: Vec<f64>,
    xtotal_init: Vec<f64>,
    mtotal: f64,
}

impl DiffGrid {
    fn from_fractions(nz: usize, dm_val: f64, col0: &[f64]) -> Self {
        let nc = 2_usize;
        let m = 3_usize;
        assert_eq!(col0.len(), nz);
        let cell_dm = vec![dm_val; nz];
        let mut mass = vec![0.0; nz * nc];
        let mut x = vec![0.0; nz * m];
        let mut xtotal_init = vec![0.0; nc];
        for (k, &x0) in col0.iter().enumerate() {
            let x1 = 1.0 - x0;
            mass[k * nc] = dm_val * x0;
            mass[k * nc + 1] = dm_val * x1;
            x[k * m] = x0;
            x[k * m + 1] = x1;
            xtotal_init[0] += dm_val * x0;
            xtotal_init[1] += dm_val * x1;
        }
        let mtotal = dm_val * to_f64(nz);
        xtotal_init[0] /= mtotal;
        xtotal_init[1] /= mtotal;
        Self {
            nz,
            nc,
            m,
            nzlo: 0,
            nzhi: nz - 1,
            cell_dm,
            ln_t: vec![12.0; nz],
            sum_mass: vec![dm_val; nz],
            mass,
            x,
            dx_dm: vec![0.0; nz * nc],
            xtotal_init,
            mtotal,
        }
    }

    fn total_species(&self, j: usize) -> f64 {
        (self.nzlo..=self.nzhi)
            .map(|k| self.mass[k * self.nc + j])
            .sum()
    }

    fn sync_xtotal_init(&mut self) {
        self.mtotal = self.sum_mass[self.nzlo..=self.nzhi].iter().sum();
        for (j, slot) in self.xtotal_init.iter_mut().enumerate().take(self.nc) {
            let mass_sum: f64 = (self.nzlo..=self.nzhi)
                .map(|k| self.mass[k * self.nc + j])
                .sum();
            *slot = mass_sum / self.mtotal;
        }
    }
}

struct RadAccelInputs {
    nz: usize,
    nzlo: usize,
    nzhi: usize,
    nc: usize,
    m: usize,
    dln_p_dm_face: Vec<f64>,
    dln_t_dm_face: Vec<f64>,
    dln_rho_dm_face: Vec<f64>,
    cell_dm: Vec<f64>,
    abar: Vec<f64>,
    free_e: Vec<f64>,
    t: Vec<f64>,
    ln_t: Vec<f64>,
    rho: Vec<f64>,
    lnd: Vec<f64>,
    r_face: Vec<f64>,
    alfa_face: Vec<f64>,
    class_z: Vec<usize>,
    class_a: Vec<f64>,
    class_fac: Vec<Option<f64>>,
    l_face: Vec<f64>,
    x: Vec<f64>,
    calculate_ionization: bool,
    nsmooth_typical_charge: usize,
    max_t_for_radaccel: f64,
    min_t_for_radaccel: f64,
    min_z_for_radaccel: isize,
    max_z_for_radaccel: isize,
    op_mono: OpMonoControls,
}

struct RadAccelOutputs {
    rho_face: Vec<f64>,
    t_face: Vec<f64>,
    four_pi_r2_rho_face: Vec<f64>,
    dln_p_dr_face: Vec<f64>,
    dln_t_dr_face: Vec<f64>,
    dln_rho_dr_face: Vec<f64>,
    z: Vec<f64>,
    typical_charge: Vec<f64>,
    xm_face: Vec<f64>,
    rad_accel_face: Vec<f64>,
    g_rad: Vec<f64>,
    log10_g_rad: Vec<f64>,
}

struct StructSetupCase {
    inp: RadAccelInputs,
    out: RadAccelOutputs,
}

impl RadAccelInputs {
    fn hu_inputs(&self) -> RadAccelHu<'_> {
        RadAccelHu {
            data: synth_op4(),
            x: &self.x,
            a: &self.class_a,
            class_z: &self.class_z,
            class_fac: &self.class_fac,
            l_face: &self.l_face,
            min_t_for_radaccel: self.min_t_for_radaccel,
            min_z_for_radaccel: self.min_z_for_radaccel,
            max_z_for_radaccel: self.max_z_for_radaccel,
            screening: false,
        }
    }

    fn call_legacy(
        &self,
        out: &mut RadAccelOutputs,
        use_hu: bool,
    ) -> Result<Option<usize>, StarError> {
        let hu = self.hu_inputs();
        setup_struct_info(
            self.nzlo,
            self.nzhi,
            self.nc,
            self.m,
            &self.dln_p_dm_face,
            &self.dln_t_dm_face,
            &self.dln_rho_dm_face,
            &self.cell_dm,
            &self.abar,
            &self.free_e,
            &self.t,
            &self.ln_t,
            &self.rho,
            &self.lnd,
            &self.r_face,
            &self.alfa_face,
            &self.class_z,
            self.calculate_ionization,
            self.nsmooth_typical_charge,
            self.max_t_for_radaccel,
            &self.op_mono,
            use_hu.then_some(&hu),
            &mut out.rho_face,
            &mut out.t_face,
            &mut out.four_pi_r2_rho_face,
            &mut out.dln_p_dr_face,
            &mut out.dln_t_dr_face,
            &mut out.dln_rho_dr_face,
            &mut out.z,
            &mut out.typical_charge,
            &mut out.xm_face,
            &mut out.rad_accel_face,
            &mut out.g_rad,
            &mut out.log10_g_rad,
        )
    }

    fn call_with_mombarg(
        &self,
        out: &mut RadAccelOutputs,
        rad_mombarg: Option<&RadAccelMombarg<'_>>,
    ) -> Result<Option<usize>, StarError> {
        setup_struct_info_with_radaccel(
            self.nz,
            self.nzlo,
            self.nzhi,
            self.nc,
            self.m,
            &self.dln_p_dm_face,
            &self.dln_t_dm_face,
            &self.dln_rho_dm_face,
            &self.cell_dm,
            &self.abar,
            &self.free_e,
            &self.t,
            &self.ln_t,
            &self.rho,
            &self.lnd,
            &self.r_face,
            &self.alfa_face,
            &self.class_z,
            self.calculate_ionization,
            self.nsmooth_typical_charge,
            self.max_t_for_radaccel,
            &self.op_mono,
            None,
            rad_mombarg,
            &mut out.rho_face,
            &mut out.t_face,
            &mut out.four_pi_r2_rho_face,
            &mut out.dln_p_dr_face,
            &mut out.dln_t_dr_face,
            &mut out.dln_rho_dr_face,
            &mut out.z,
            &mut out.typical_charge,
            &mut out.xm_face,
            &mut out.rad_accel_face,
            &mut out.g_rad,
            &mut out.log10_g_rad,
        )
    }
}

impl StructSetupCase {
    fn standard(nz: usize, t_val: f64, rho_val: f64) -> Self {
        let nc = 4_usize;
        let m = nc + 1;
        let mut x = vec![0.0; nz * m];
        for row in x.chunks_exact_mut(m) {
            row[0] = 0.70;
            row[1] = 0.28;
            row[2] = 0.015;
            row[3] = 0.005;
        }
        Self {
            inp: RadAccelInputs {
                nz,
                nzlo: 0,
                nzhi: nz - 1,
                nc,
                m,
                dln_p_dm_face: vec![-1.0e-30; nz],
                dln_t_dm_face: vec![-2.5e-31; nz],
                dln_rho_dm_face: vec![-7.5e-31; nz],
                cell_dm: vec![1.0e28; nz],
                abar: vec![1.29; nz],
                free_e: vec![0.85; nz],
                t: vec![t_val; nz],
                ln_t: vec![log(t_val); nz],
                rho: vec![rho_val; nz],
                lnd: vec![log(rho_val); nz],
                r_face: (0..nz).map(|k| 7.0e10 - 1.0e9 * to_f64(k)).collect(),
                alfa_face: vec![0.5; nz],
                class_z: vec![1, 2, 6, 26],
                class_a: vec![1.0, 4.0, 12.0, 56.0],
                class_fac: vec![Some(1.0); nc],
                l_face: vec![3.8e33; nz],
                x,
                calculate_ionization: true,
                nsmooth_typical_charge: 0,
                max_t_for_radaccel: 1.0e7,
                min_t_for_radaccel: 5.0e4,
                min_z_for_radaccel: 6,
                max_z_for_radaccel: 26,
                op_mono: OpMonoControls::default(),
            },
            out: RadAccelOutputs {
                rho_face: vec![0.0; nz],
                t_face: vec![0.0; nz],
                four_pi_r2_rho_face: vec![0.0; nz],
                dln_p_dr_face: vec![0.0; nz],
                dln_t_dr_face: vec![0.0; nz],
                dln_rho_dr_face: vec![0.0; nz],
                z: vec![0.0; nz * m],
                typical_charge: vec![1.0; nz * nc],
                xm_face: vec![0.0; nz],
                rad_accel_face: vec![0.0; nz * m],
                g_rad: vec![0.0; nz * nc],
                log10_g_rad: vec![1.0; nz * nc],
            },
        }
    }
}

#[test]
fn smooth_x_multi_species_conserves_species_mass() {
    let mut g = DiffGrid::from_fractions(
        7,
        1.0e6,
        &[0.9, 0.2, 0.85, 0.15, 0.8, 0.25, 0.7],
    );
    let initial_light = g.total_species(0);
    let initial_heavy = g.total_species(1);

    smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        2,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("smooth_x multi species");

    assert_close(
        "species0",
        g.total_species(0),
        initial_light,
        1.0e-14,
        1.0e-12,
    );
    assert_close(
        "species1",
        g.total_species(1),
        initial_heavy,
        1.0e-14,
        1.0e-12,
    );
}

#[test]
fn smooth_x_multi_species_reduces_interior_roughness() {
    let mut g =
        DiffGrid::from_fractions(6, 1.0e6, &[0.2, 0.2, 0.8, 0.2, 0.2, 0.2]);
    let peak_before = g
        .mass
        .chunks_exact(g.nc)
        .zip(g.sum_mass.iter())
        .map(|(row, &sm)| row[0] / sm)
        .fold(0.0_f64, f64::max);

    smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        3,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("smooth_x reduces peak spike");

    let peak_after = g
        .mass
        .chunks_exact(g.nc)
        .zip(g.sum_mass.iter())
        .map(|(row, &sm)| row[0] / sm)
        .fold(0.0_f64, f64::max);
    assert!(peak_after < peak_before);
}

#[test]
fn smooth_x_above_max_lnt_halts_smoothing_at_cutoff() {
    let mut g =
        DiffGrid::from_fractions(6, 1.0e6, &[0.8, 0.2, 0.8, 0.2, 0.9, 0.1]);
    g.ln_t[1] = 25.0;
    g.ln_t[2] = 25.0;
    g.ln_t[3] = 25.0;
    let tail_before = [g.mass[4 * g.nc], g.mass[5 * g.nc]];

    smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("smooth_x stops at max_lnt");

    assert_eq!(g.mass[4 * g.nc].to_bits(), tail_before[0].to_bits());
    assert_eq!(g.mass[5 * g.nc].to_bits(), tail_before[1].to_bits());
}

#[test]
fn smooth_x_zero_count_leaves_mass_bit_identical() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.2, 0.8, 0.2, 0.8]);
    let snap = g.mass.clone();

    smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        0,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("smooth_x zero passes");

    assert_eq!(g.mass, snap);
}

#[test]
fn smooth_x_negative_cell_mass_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5; 5]);
    g.mass[0] = 1.0e3;
    g.mass[1] = 1.0e6 - 1.0e3;
    g.mass[g.nc] = -5.0e5;
    g.mass[g.nc + 1] = 1.5e6;
    g.mass[2 * g.nc] = 1.0e3;
    g.mass[2 * g.nc + 1] = 1.0e6 - 1.0e3;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative cell mass fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(1));
}

#[test]
fn smooth_x_negative_prev_mass_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5; 5]);
    g.mass[0] = -1.0e5;
    g.mass[1] = 1.1e6;
    g.mass[g.nc] = 8.0e5;
    g.mass[g.nc + 1] = 2.0e5;
    g.mass[2 * g.nc] = 5.0e5;
    g.mass[2 * g.nc + 1] = 5.0e5;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative prev cell mass fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(0));
}

#[test]
fn smooth_x_negative_next_mass_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5; 5]);
    g.mass[0] = 5.0e5;
    g.mass[1] = 5.0e5;
    g.mass[g.nc] = 8.0e5;
    g.mass[g.nc + 1] = 2.0e5;
    g.mass[2 * g.nc] = -1.0e5;
    g.mass[2 * g.nc + 1] = 1.1e6;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative next cell mass fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(2));
}

#[test]
fn smooth_x_negative_sum_00_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.2, 0.8, 0.4, 0.6]);
    g.mass[g.nc + 1] = -1.0e6;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_00 fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(1));
}

#[test]
fn smooth_x_negative_sum_m1_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.2, 0.8, 0.4, 0.6]);
    g.mass[1] = -1.0e6;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_m1 fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(0));
}

#[test]
fn smooth_x_negative_sum_p1_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.2, 0.8, 0.4, 0.6]);
    g.mass[2 * g.nc + 1] = -1.0e6;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_p1 fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(2));
}

#[test]
fn smooth_x_mismatched_sum_mass_triggers_xavg_check_error() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.2, 0.8, 0.4, 0.6]);
    g.sum_mass[0] = 5.0e6;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("mismatched sum_mass triggers xavg mismatch");
    assert!(err.is_fatal);
}

#[test]
fn smooth_x_negative_sum_after_loop_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5, 0.5, 0.5, 0.5, 0.5]);
    g.ln_t[3] = 25.0;
    g.sum_mass[4] = -1.0;

    let err = smooth_x(
        g.nc,
        g.nzlo,
        g.nzhi,
        1,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("post-loop negative sum_mass fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(4));
}

#[test]
fn fix_single_point_extremes_above_max_lnt_leaves_hot_zone_unchanged() {
    let mut g =
        DiffGrid::from_fractions(6, 1.0e6, &[0.5, 0.5, 0.9, 0.1, 0.9, 0.1]);
    g.ln_t[2] = 25.0;
    let hot_spike = g.mass[4 * g.nc];

    fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("fix_single_point_extremes stops at max_lnt");

    assert_eq!(g.mass[4 * g.nc].to_bits(), hot_spike.to_bits());
}

#[test]
fn fix_single_point_extremes_two_zones_skips_interior_check() {
    let mut g = DiffGrid::from_fractions(2, 1.0e6, &[0.9, 0.1]);
    let snap = g.mass.clone();

    fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect("nzhi < nzlo + 2 skips loop");

    assert_eq!(g.mass, snap);
}

#[test]
fn fix_single_point_extremes_negative_sum_k_returns_fatal() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.1, 0.8, 0.5, 0.5]);
    g.mass[g.nc + 1] = -2.0e6;

    let err = fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_mass[k] returns fatal");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(1));
}

#[test]
fn fix_single_point_extremes_negative_sum_k1_returns_fatal() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.8, 0.1, 0.8, 0.5, 0.5]);
    g.mass[2 * g.nc + 1] = -2.0e6;

    let err = fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_mass[k1] returns fatal");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(2));
}

#[test]
fn fix_single_point_extremes_negative_sum_in_pass3_returns_fatal() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5, 0.5, 0.5, 0.5, 0.5]);
    g.sum_mass[0] = -1.0;

    let err = fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("negative sum_mass in check 3a fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(0));
}

#[test]
fn fix_single_point_extremes_species_exceeding_sum_returns_fatal() {
    let mut g = DiffGrid::from_fractions(5, 1.0e6, &[0.5, 0.5, 0.5, 0.5, 0.5]);
    g.sum_mass[4] = 1.0e5;

    let err = fix_single_point_extremes(
        g.nc,
        g.nzlo,
        g.nzhi,
        20.0,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
    )
    .expect_err("mass exceeding sum_mass in check 3b fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(4));
}

#[test]
fn fix_negative_masses_widens_window_to_conserve_species_mass() {
    let mut g = DiffGrid::from_fractions(
        7,
        1.0e4,
        &[0.5, 0.01, 0.01, 0.01, 0.01, 0.01, 0.5],
    );
    g.mass[0] = 5.0e3;
    g.mass[g.nc] = 400.0;
    g.mass[2 * g.nc] = 400.0;
    g.mass[3 * g.nc] = -100.0;
    g.mass[4 * g.nc] = 400.0;
    g.mass[5 * g.nc] = 400.0;
    let initial_spec = g.total_species(0);

    fix_negative_masses(g.nc, g.nzlo, g.nzhi, &g.cell_dm, &mut g.mass)
        .expect("widened window conserves negative mass fix");

    assert!(g.mass.iter().all(|&m| m >= 0.0));
    assert_close(
        "conserved_widened",
        g.total_species(0),
        initial_spec,
        1.0e-12,
        1.0e-9,
    );
}

#[test]
fn fix_negative_masses_negative_bracket_zeros_cell_mass() {
    let mut g = DiffGrid::from_fractions(5, 1.0e4, &[0.5, 0.5, 0.5, 0.5, 0.5]);
    g.mass[g.nc] = -10.0;
    g.mass[2 * g.nc] = -5.0;
    g.mass[3 * g.nc] = -20.0;

    fix_negative_masses(g.nc, g.nzlo, g.nzhi, &g.cell_dm, &mut g.mass)
        .expect("negative neighbors force zeroing without error");

    assert_eq!(g.mass[2 * g.nc].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn fix_negative_masses_overflow_conservation_error_returns_fatal() {
    let mut g = DiffGrid::from_fractions(4, 1.0e4, &[0.5, 0.5, 0.5, 0.5]);
    g.mass[0] = 1.0e308;
    g.mass[g.nc] = -1.0e308;
    g.mass[2 * g.nc] = 1.0e308;

    let err =
        fix_negative_masses(g.nc, g.nzlo, g.nzhi, &g.cell_dm, &mut g.mass)
            .expect_err("overflow conservation mismatch triggers fatal");
    assert!(err.is_fatal);
}

#[test]
fn fix_species_conservation_tiny_nonzero_init_zero_mass_skips_division() {
    let mut g = DiffGrid::from_fractions(3, 1.0e4, &[0.0, 0.0, 0.0]);
    let xtotal_init = [1.0e-20, 1.0];

    fix_species_conservation(
        g.nc,
        g.nzlo,
        g.nzhi,
        g.mtotal,
        &xtotal_init,
        1.0e-8,
        1.0e-8,
        &mut g.mass,
        &mut g.sum_mass,
    )
    .expect("zero total mass with tiny xtotal_init skips division");

    assert_eq!(g.mass[0].to_bits(), 0.0_f64.to_bits());
    assert_close("sum_mass_0", g.sum_mass[0], 1.0e4, 1.0e-12, 1.0e-12);
}

#[test]
fn fix_species_conservation_negative_sum_after_zero_init_returns_fatal() {
    let mut g = DiffGrid::from_fractions(3, 1.0e4, &[0.0, 0.0, 0.0]);
    g.mass[g.nc + 1] = -2.0e4;
    let xtotal_init = [0.0, 0.0];

    let err = fix_species_conservation(
        g.nc,
        g.nzlo,
        g.nzhi,
        g.mtotal,
        &xtotal_init,
        1.0e-8,
        1.0e-8,
        &mut g.mass,
        &mut g.sum_mass,
    )
    .expect_err("negative sum_mass fails species conservation");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(1));
}

#[test]
fn get1_dx_dm_moderate_mass_matches_van_leer_interior_slope() {
    let mut g =
        DiffGrid::from_fractions(5, 1.0e6, &[0.1, 0.25, 0.45, 0.70, 0.90]);
    get1_dx_dm(1, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect("get1_dx_dm zone 1");

    let slope_k1 = g.dx_dm[g.nc];
    let sm1 = (0.1 - 0.25) / 1.0e6;
    let s00 = (0.25 - 0.45) / 1.0e6;
    let want = f64::midpoint(sm1, s00);
    assert_close("interior_van_leer_k1", slope_k1, want, 1.0e-12, 1.0e-18);
}

#[test]
fn get1_dx_dm_outer_boundary_positive_slope_stays_within_cell_bound() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.8, 0.7, 0.6, 0.5]);
    get1_dx_dm(0, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect("get1_dx_dm nzlo slope");

    let x0 = 0.8;
    let slope0 = g.dx_dm[0];
    let half_dm = 0.5e6;
    assert!(slope0 > 0.0);
    assert!(x0 - slope0 * half_dm >= 0.0);
    assert!(x0 + slope0 * half_dm <= 1.0);
}

#[test]
fn get1_dx_dm_outer_boundary_overshoot_clamps_slope_to_zero() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.05, 0.85, 0.90, 0.95]);
    get1_dx_dm(0, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect("get1_dx_dm nzlo overshoot");

    assert_close("clamped_zero_nzlo", g.dx_dm[0], 0.0, 0.0, 1.0e-30);
}

#[test]
fn get1_dx_dm_inner_boundary_steep_slope_clamps_to_zero() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.8, 0.85, 0.90, 0.05]);
    get1_dx_dm(3, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect("get1_dx_dm nzhi overshoot");

    assert_close("clamped_zero_nzhi", g.dx_dm[3 * g.nc], 0.0, 0.0, 1.0e-30);
}

#[test]
fn get1_dx_dm_inner_boundary_valid_slope_matches_half_step_difference() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.2, 0.4, 0.6, 0.8]);
    get1_dx_dm(3, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect("get1_dx_dm nzhi monotone");

    let expected = (0.6 - 0.8) / 1.0e6;
    assert_close("nzhi_slope", g.dx_dm[3 * g.nc], expected, 1.0e-12, 1.0e-18);
}

#[test]
fn get1_dx_dm_positive_slope_sum_balances_to_zero_across_faces() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.2, 0.4, 0.6, 0.8]);
    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("get1_dx_dm zone");
    }

    for pair in g.dx_dm.chunks_exact(g.nc) {
        let sum_slope = pair[0] + pair[1];
        assert_close("slope_sum", sum_slope, 0.0, 1.0e-12, 1.0e-18);
    }
}

#[test]
fn get1_dx_dm_negative_slope_sum_balances_to_zero_across_faces() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.8, 0.6, 0.4, 0.2]);
    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("get1_dx_dm zone decreasing");
    }

    for pair in g.dx_dm.chunks_exact(g.nc) {
        let sum_slope = pair[0] + pair[1];
        assert_close("slope_sum_neg", sum_slope, 0.0, 1.0e-12, 1.0e-18);
    }
}

#[test]
fn get1_dx_dm_post_balance_violation_zeros_invalid_face() {
    let nc = 3_usize;
    let nz = 4_usize;
    let dm = 1.0e6;
    let sum_mass = vec![dm; nz];
    let mut mass = vec![0.0; nz * nc];
    let rows = [
        [0.4, 0.4, 0.2],
        [0.45, 0.45, 0.1],
        [0.5, 0.499, 0.001],
        [0.9, 0.09, 0.01],
    ];
    for (cell_row, &src_row) in mass.chunks_exact_mut(nc).zip(rows.iter()) {
        for (dst, &frac) in cell_row.iter_mut().zip(src_row.iter()) {
            *dst = dm * frac;
        }
    }
    let mut dx_dm = vec![0.0; nz * nc];
    for k in 0..nz {
        get1_dx_dm(k, nc, 0, nz - 1, &mass, &sum_mass, &mut dx_dm)
            .expect("zone 3-species");
    }

    assert!(dx_dm[2 * nc + 2].abs() <= 2.0 * 0.001 / dm);
}

#[test]
fn get1_dx_dm_tiny_cell_sum_zeros_all_slopes() {
    let mut g = DiffGrid::from_fractions(4, 100.0, &[0.2, 0.4, 0.6, 0.8]);
    g.dx_dm.fill(1.0);

    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("tiny sum_mass zeros slopes");
    }

    for row in g.dx_dm.chunks_exact(g.nc) {
        assert_close("zeroed_tiny", row[0], 0.0, 0.0, 1.0e-30);
    }
}

#[test]
fn get1_dx_dm_tiny_neighbor_sum_zeros_neighbor_face() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.2, 0.4, 0.6, 0.8]);
    g.sum_mass[0] = 100.0;
    g.mass[0] = 20.0;
    g.mass[1] = 80.0;
    g.sum_mass[3] = 100.0;
    g.mass[3 * g.nc] = 80.0;
    g.mass[3 * g.nc + 1] = 20.0;

    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("tiny outer/inner neighbor zeros boundary slopes");
    }

    assert_close("nbr0", g.dx_dm[0], 0.0, 0.0, 1.0e-30);
    assert_close("nbr1", g.dx_dm[g.nc], 0.0, 0.0, 1.0e-30);
    assert_close("nbr2", g.dx_dm[2 * g.nc], 0.0, 0.0, 1.0e-30);
    assert_close("nbr3", g.dx_dm[3 * g.nc], 0.0, 0.0, 1.0e-30);
}

#[test]
fn get1_dx_dm_out_of_range_zone_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.2, 0.4, 0.6, 0.8]);
    let err = get1_dx_dm(3, g.nc, 1, 2, &g.mass, &g.sum_mass, &mut g.dx_dm)
        .expect_err("k outside 1..=2 fails");
    assert!(err.is_fatal);
    assert_eq!(err.bad_k, Some(3));
}

#[test]
fn redistribute_mass_nonzero_slopes_conserves_total_species_mass() {
    let mut g =
        DiffGrid::from_fractions(6, 1.0e6, &[0.2, 0.3, 0.5, 0.7, 0.85, 0.95]);
    g.sum_mass = vec![1.2e6, 0.8e6, 1.1e6, 0.9e6, 1.3e6, 0.7e6];
    for (k, &sm) in g.sum_mass.iter().enumerate() {
        let f0 = g.x[k * g.m];
        g.mass[k * g.nc] = sm * f0;
        g.mass[k * g.nc + 1] = sm * (1.0 - f0);
    }
    g.sync_xtotal_init();
    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("slope");
    }

    redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect("redistribute_mass with slopes");

    let remapped0: f64 = g
        .cell_dm
        .iter()
        .zip(g.x.chunks_exact(g.m))
        .map(|(&dm_val, row)| dm_val * row[0])
        .sum();
    let expected0 = g.mtotal * g.xtotal_init[0];
    assert_close("redist_spec0", remapped0, expected0, 1.0e-12, 1.0e-8);
}

#[test]
fn redistribute_mass_nonzero_slopes_normalizes_remapped_fractions() {
    let mut g = DiffGrid::from_fractions(4, 1.0e6, &[0.2, 0.4, 0.6, 0.8]);
    g.sum_mass = vec![1.5e6, 0.5e6, 1.5e6, 0.5e6];
    for (k, &sm) in g.sum_mass.iter().enumerate() {
        let f0 = g.x[k * g.m];
        g.mass[k * g.nc] = sm * f0;
        g.mass[k * g.nc + 1] = sm * (1.0 - f0);
    }
    g.sync_xtotal_init();
    for k in g.nzlo..=g.nzhi {
        get1_dx_dm(k, g.nc, g.nzlo, g.nzhi, &g.mass, &g.sum_mass, &mut g.dx_dm)
            .expect("slope");
    }

    redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect("redistribute_mass normalizes new cells");

    assert_close("cell0_subcell_integral", g.x[0], 0.15, 1.0e-13, 1.0e-14);
    for row in g.x.chunks_exact(g.m) {
        assert_close("xsum_one", row[0] + row[1], 1.0, 1.0e-14, 1.0e-14);
        assert!((0.0..=1.0).contains(&row[0]));
        assert!((0.0..=1.0).contains(&row[1]));
    }
}

#[test]
fn redistribute_mass_tiny_source_cell_in_integrate_conserves_mass() {
    let mut g = DiffGrid::from_fractions(3, 1.0e3, &[0.5, 0.5, 0.5]);
    g.sum_mass = vec![1.0e-12, 2.0e3, 1.0e3];
    for (k, &sm) in g.sum_mass.iter().enumerate() {
        g.mass[k * g.nc] = 0.5 * sm;
        g.mass[k * g.nc + 1] = 0.5 * sm;
    }
    g.sync_xtotal_init();

    redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect("tiny source cell returns zero without failure");

    assert_close("remapped_x0", g.x[0], 0.5, 1.0e-12, 1.0e-12);
}

#[test]
fn redistribute_mass_nonfinite_mass_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(3, 1.0e4, &[0.5, 0.5, 0.5]);
    g.sum_mass[0] = f64::NAN;

    let err = redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect_err("NaN sum_mass fails");
    assert!(err.is_fatal);
}

#[test]
fn redistribute_mass_negative_next_source_sum_falls_back_to_retry() {
    let mut g = DiffGrid::from_fractions(3, 2.0e3, &[0.5, 0.5, 0.5]);
    g.sum_mass = vec![1.0e3, -5.0, 2.0e3];
    g.cell_dm = vec![2.0e3, 500.0, 500.0];

    let err = redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect_err("negative next source triggers retry");
    assert!(!err.is_fatal);
}

#[test]
fn redistribute_mass_depleted_source_exceeds_iters_with_retry_error() {
    let mut g = DiffGrid::from_fractions(4, 2.0e3, &[0.5, 0.5, 0.5, 0.5]);
    g.sum_mass = vec![1.0e3, 0.0, 0.0, 0.0];

    let err = redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect_err("depleted source triggers retry after max_iters");
    assert!(!err.is_fatal);
}

#[test]
fn redistribute_mass_excess_x_sum_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(3, 2.0e3, &[0.6, 0.6, 0.6]);
    g.mass[0] = 1.2e3;
    g.mass[1] = 1.2e3;

    let err = redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect_err("sum_x > 1 triggers fatal");
    assert!(err.is_fatal);
}

#[test]
fn redistribute_mass_excess_moved_ratio_returns_fatal_diagnostics() {
    let mut g = DiffGrid::from_fractions(3, 2.0e3, &[0.5, 0.5, 0.5]);
    g.sum_mass[2] = 4.0e3;
    g.mass[2 * g.nc] = 2.0e3;
    g.mass[2 * g.nc + 1] = 2.0e3;

    let err = redistribute_mass(
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        g.nz,
        &mut g.sum_mass,
        &g.mass,
        &g.dx_dm,
        &g.xtotal_init,
        &g.cell_dm,
        &mut g.x,
    )
    .expect_err("total_moved != total_source fails");
    assert!(err.is_fatal);
}

#[test]
fn fixup_multi_species_moderate_mass_conserves_mass_fractions() {
    let mut g =
        DiffGrid::from_fractions(6, 1.0e6, &[0.9, 0.2, 0.8, 0.2, 0.7, 0.3]);
    let xtotal_work = g.xtotal_init.clone();

    fixup(
        g.nz,
        g.nc,
        g.m,
        g.nzlo,
        g.nzhi,
        1.0e-30,
        1.0e-8,
        1.0e-8,
        &g.cell_dm,
        g.mtotal,
        &xtotal_work,
        &mut g.x,
        &g.ln_t,
        &mut g.sum_mass,
        &mut g.mass,
        &mut g.dx_dm,
    )
    .expect("full fixup succeeds");

    let mut total_spec0 = 0.0;
    for (row, &dm_val) in g.x.chunks_exact(g.m).zip(g.cell_dm.iter()) {
        assert_close("fixup_row_sum", row[0] + row[1], 1.0, 1.0e-12, 1.0e-12);
        total_spec0 += dm_val * row[0];
    }
    assert_close(
        "fixup_spec0_frac",
        total_spec0 / g.mtotal,
        xtotal_work[0],
        1.0e-10,
        1.0e-10,
    );
}

#[test]
fn get_limit_coeffs_intermediate_zone_matches_cosine_taper() {
    let gamma = [5.0, 15.0, 25.0];
    let temp = [1.0e6; 3];
    let phase = [0.0; 3];
    let mut out = [0.0; 3];

    let k_max = get_limit_coeffs(
        0, 2, 10.0, 20.0, 1.0e5, 1.0e4, &gamma, &temp, &phase, &mut out,
    );

    let want_mid = 0.5 * (1.0 - cos(PI * (20.0 - 15.0) / (20.0 - 10.0)));
    assert_eq!(k_max, 1);
    assert_close("taper_mid", out[1], want_mid, 1.0e-12, 1.0e-12);
    assert_close("high_gamma_zero", out[2], 0.0, 1.0e-12, 1.0e-12);
}

#[test]
fn get_limit_coeffs_high_gamma_forces_zero_limit_coeff() {
    let gamma = [25.0; 3];
    let temp = [1.0e6; 3];
    let phase = [0.0; 3];
    let mut out = [1.0; 3];

    let k_max = get_limit_coeffs(
        0, 2, 10.0, 20.0, 1.0e5, 1.0e4, &gamma, &temp, &phase, &mut out,
    );
    assert_eq!(k_max, 0);
    assert!(out[1..].iter().all(|&c| c.to_bits() == 0.0_f64.to_bits()));
}

#[test]
fn get_limit_coeffs_cold_temperature_forces_zero_limit_coeff() {
    let gamma = [0.0; 3];
    let temp = [1.0e3; 3];
    let phase = [0.0; 3];
    let mut out = [1.0; 3];

    let k_max = get_limit_coeffs(
        0, 2, 10.0, 20.0, 1.0e5, 1.0e4, &gamma, &temp, &phase, &mut out,
    );
    assert_eq!(k_max, 0);
    assert!(out[1..].iter().all(|&c| c.to_bits() == 0.0_f64.to_bits()));
}

#[test]
fn get_limit_coeffs_solid_phase_forces_zero_limit_coeff() {
    let gamma = [0.0; 3];
    let temp = [1.0e6; 3];
    let phase = [1.0; 3];
    let mut out = [1.0; 3];

    let k_max = get_limit_coeffs(
        0, 2, 10.0, 20.0, 1.0e5, 1.0e4, &gamma, &temp, &phase, &mut out,
    );
    assert_eq!(k_max, 0);
    assert!(out[1..].iter().all(|&c| c.to_bits() == 0.0_f64.to_bits()));
}

#[test]
fn get_limit_coeffs_hot_low_gamma_liquid_keeps_unit_limit_coeff() {
    let gamma = [5.0; 3];
    let temp = [1.0e6; 3];
    let phase = [0.0; 3];
    let mut out = [0.0; 3];

    let k_max = get_limit_coeffs(
        0, 2, 10.0, 20.0, 1.0e5, 1.0e4, &gamma, &temp, &phase, &mut out,
    );
    assert_eq!(k_max, 2);
    assert!(out[1..].iter().all(|&c| (c - 1.0).abs() < 1.0e-15));
}

#[test]
fn set1_g_rad_hu_active_metals_returns_finite_positive_acceleration() {
    let iz = [1, 2, 6, 14, 26];
    let iz_rad = [6, 14, 26];
    let a = [1.0, 4.0, 12.0, 28.0, 56.0];
    let x = [0.70, 0.28, 0.01, 0.005, 0.005];
    let fac = [Some(1.0); 5];

    let res = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-5,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect("set1_g_rad_hu valid call");

    assert!(res.message.is_none());
    for (&g_val, &lg_val) in
        res.g_rad.iter().zip(res.log10_g_rad.iter()).skip(2)
    {
        assert!(g_val.is_finite() && g_val > 0.0);
        assert_close("exp10_log10", g_val, exp10(lg_val), 1.0e-12, 1.0e-20);
    }
}

#[test]
fn set1_g_rad_hu_flux_scales_linearly_with_luminosity() {
    let iz = [1, 2, 6, 26];
    let iz_rad = [6, 26];
    let a = [1.0, 4.0, 12.0, 56.0];
    let x = [0.70, 0.28, 0.015, 0.005];
    let fac = [Some(1.0); 4];

    let lo = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-5,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect("low luminosity");
    let hi = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-5,
        7.6e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect("double luminosity");

    assert_close("c_linear_flux", hi.g_rad[2], 2.0 * lo.g_rad[2], 1.0e-5, 0.0);
    assert_close(
        "fe_linear_flux",
        hi.g_rad[3],
        2.0 * lo.g_rad[3],
        1.0e-5,
        0.0,
    );
}

#[test]
fn set1_g_rad_hu_excluded_elements_keep_default_radaccel() {
    let iz = [1, 2, 6, 26];
    let iz_rad = [6, 26];
    let a = [1.0, 4.0, 12.0, 56.0];
    let x = [0.70, 0.28, 0.015, 0.005];
    let fac = [Some(1.0); 4];

    let res = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-5,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect("excluded elements default");

    assert_eq!(res.log10_g_rad[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(res.log10_g_rad[1].to_bits(), 1.0_f64.to_bits());
    assert_eq!(res.g_rad[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(res.g_rad[1].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn set1_g_rad_hu_missing_class_fac_returns_invalid_input() {
    let iz = [1, 2, 6, 26];
    let iz_rad = [6, 26];
    let a = [1.0, 4.0, 12.0, 56.0];
    let x = [0.70, 0.28, 0.015, 0.005];
    let fac = [Some(1.0), Some(1.0), None, Some(1.0)];

    let err = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-5,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect_err("missing class_fac errors");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set1_g_rad_hu_out_of_range_density_returns_ierr101_message() {
    let iz = [1, 2, 6, 26];
    let iz_rad = [6, 26];
    let a = [1.0, 4.0, 12.0, 56.0];
    let x = [0.70, 0.28, 0.015, 0.005];
    let fac = [Some(1.0); 4];

    let res = set1_g_rad_hu(
        2,
        &iz,
        &iz_rad,
        1.1e5,
        1.0e-15,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect("ierr=101 returns diagnostic message");

    assert!(res.message.is_some());
    assert!(res.g_rad.iter().all(|&g| g.to_bits() == 0.0_f64.to_bits()));
    assert!(res
        .log10_g_rad
        .iter()
        .all(|&v| v.to_bits() == 1.0_f64.to_bits()));
}

#[test]
fn set1_g_rad_hu_out_of_range_temperature_returns_invalid_input() {
    let iz = [1, 2, 6, 26];
    let iz_rad = [6, 26];
    let a = [1.0, 4.0, 12.0, 56.0];
    let x = [0.70, 0.28, 0.015, 0.005];
    let fac = [Some(1.0); 4];

    let err = set1_g_rad_hu(
        1,
        &iz,
        &iz_rad,
        100.0,
        1.0e-5,
        3.8e33,
        7.0e10,
        &a,
        &x,
        false,
        &fac,
        synth_op4(),
    )
    .expect_err("ierr=102 propagates InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn calc_g_rad_hu_sets_finite_face_accelerations_up_to_kmax() {
    let mut sc = StructSetupCase::standard(5, 1.1e5, 1.0e-5);
    sc.out.rho_face.fill(1.0e-5);
    sc.out.t_face.fill(1.1e5);
    let hu = sc.inp.hu_inputs();

    calc_g_rad_hu(
        0,
        4,
        sc.inp.nc,
        sc.inp.m,
        3,
        &hu,
        &sc.out.rho_face,
        &sc.inp.r_face,
        &sc.out.t_face,
        &sc.inp.alfa_face,
        &mut sc.out.log10_g_rad,
        &mut sc.out.g_rad,
        &mut sc.out.rad_accel_face,
    )
    .expect("calc_g_rad_hu valid");

    for row in sc.out.rad_accel_face.chunks_exact(sc.inp.m).skip(1).take(3) {
        assert!(row[2] > 0.0);
        assert!(row[3] > 0.0);
        assert_eq!(row[sc.inp.nc].to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn calc_g_rad_hu_cold_face_leaves_log10_unset_bits() {
    let mut sc = StructSetupCase::standard(5, 1.1e5, 1.0e-5);
    sc.out.rho_face.fill(1.0e-5);
    sc.out.t_face.fill(1.1e5);
    sc.out.t_face[1] = 1.0e4;
    let hu = sc.inp.hu_inputs();

    calc_g_rad_hu(
        0,
        4,
        sc.inp.nc,
        sc.inp.m,
        3,
        &hu,
        &sc.out.rho_face,
        &sc.inp.r_face,
        &sc.out.t_face,
        &sc.inp.alfa_face,
        &mut sc.out.log10_g_rad,
        &mut sc.out.g_rad,
        &mut sc.out.rad_accel_face,
    )
    .expect("calc_g_rad_hu cold face leaves unset sentinel");

    for &lg_val in &sc.out.log10_g_rad[sc.inp.nc..2 * sc.inp.nc] {
        assert_eq!(lg_val.to_bits(), LOG10_G_RAD_UNSET_BITS);
    }
}

#[test]
fn calc_g_rad_hu_zeros_faces_outside_active_kmax_range() {
    let mut sc = StructSetupCase::standard(5, 1.1e5, 1.0e-5);
    sc.out.rho_face.fill(1.0e-5);
    sc.out.t_face.fill(1.1e5);
    sc.out.g_rad.fill(99.0);
    let hu = sc.inp.hu_inputs();

    calc_g_rad_hu(
        0,
        4,
        sc.inp.nc,
        sc.inp.m,
        2,
        &hu,
        &sc.out.rho_face,
        &sc.inp.r_face,
        &sc.out.t_face,
        &sc.inp.alfa_face,
        &mut sc.out.log10_g_rad,
        &mut sc.out.g_rad,
        &mut sc.out.rad_accel_face,
    )
    .expect("calc_g_rad_hu zeros beyond kmax");

    assert_eq!(
        sc.out.rad_accel_face[..sc.inp.m],
        sc.out.rad_accel_face[sc.inp.m..2 * sc.inp.m]
    );
    for k in [0_usize, 3, 4] {
        assert!(sc.out.g_rad[k * sc.inp.nc..(k + 1) * sc.inp.nc]
            .iter()
            .all(|v| v.to_bits() == 0.0_f64.to_bits()));
        assert!(sc.out.log10_g_rad[k * sc.inp.nc..(k + 1) * sc.inp.nc]
            .iter()
            .all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }
}

#[test]
fn calc_g_rad_hu_out_of_range_density_sets_message_with_default_grad() {
    let mut sc = StructSetupCase::standard(4, 1.1e5, 1.0e-15);
    sc.out.rho_face.fill(1.0e-15);
    sc.out.t_face.fill(1.1e5);
    let hu = sc.inp.hu_inputs();

    calc_g_rad_hu(
        0,
        3,
        sc.inp.nc,
        sc.inp.m,
        3,
        &hu,
        &sc.out.rho_face,
        &sc.inp.r_face,
        &sc.out.t_face,
        &sc.inp.alfa_face,
        &mut sc.out.log10_g_rad,
        &mut sc.out.g_rad,
        &mut sc.out.rad_accel_face,
    )
    .expect("calc_g_rad_hu ierr=101 logs message and succeeds");

    for row in sc.out.g_rad.chunks_exact(sc.inp.nc).skip(1) {
        assert!(row.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));
    }
    for row in sc.out.log10_g_rad.chunks_exact(sc.inp.nc).skip(1) {
        assert!(row.iter().all(|v| v.to_bits() == 1.0_f64.to_bits()));
    }
}

#[test]
fn calc_g_rad_hu_out_of_range_temperature_propagates_error() {
    let mut sc = StructSetupCase::standard(4, 100.0, 1.0e-5);
    sc.inp.min_t_for_radaccel = 10.0;
    sc.out.rho_face.fill(1.0e-5);
    sc.out.t_face.fill(100.0);
    let hu = sc.inp.hu_inputs();

    let err = calc_g_rad_hu(
        0,
        3,
        sc.inp.nc,
        sc.inp.m,
        3,
        &hu,
        &sc.out.rho_face,
        &sc.inp.r_face,
        &sc.out.t_face,
        &sc.inp.alfa_face,
        &mut sc.out.log10_g_rad,
        &mut sc.out.g_rad,
        &mut sc.out.rad_accel_face,
    )
    .expect_err("ierr=102 error propagates");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn update_rad_accel_face_converts_log10_with_zero_electron_slot() {
    let nc = 3_usize;
    let m = 4_usize;
    let nz = 4_usize;
    let mut log10_g_rad = vec![1.0; nz * nc];
    log10_g_rad[nc] = 2.0;
    log10_g_rad[nc + 1] = 3.0;
    log10_g_rad[2 * nc] = 4.0;
    let mut rad_accel_face = vec![99.0; nz * m];

    update_rad_accel_face(0, nc, m, 2, &log10_g_rad, &mut rad_accel_face)
        .expect("update_rad_accel_face valid");

    assert_close("face1_ion0", rad_accel_face[m], 100.0, 1.0e-12, 1.0e-12);
    assert_close(
        "face1_ion1",
        rad_accel_face[m + 1],
        1_000.0,
        1.0e-12,
        1.0e-12,
    );
    assert_eq!(rad_accel_face[m + nc].to_bits(), 0.0_f64.to_bits());
    assert_eq!(rad_accel_face[..m], rad_accel_face[m..2 * m]);
}

#[test]
fn update_rad_accel_face_unset_cold_face_returns_invalid_input() {
    let nc = 2_usize;
    let m = 3_usize;
    let nz = 3_usize;
    let mut log10_g_rad = vec![1.0; nz * nc];
    log10_g_rad[nc] = f64::from_bits(LOG10_G_RAD_UNSET_BITS);
    let mut rad_accel_face = vec![0.0; nz * m];

    let err =
        update_rad_accel_face(0, nc, m, 2, &log10_g_rad, &mut rad_accel_face)
            .expect_err("unset log10_g_rad returns InvalidInput");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn setup_struct_info_hu_populates_radaccel_faces_below_max_t() {
    let mut sc = StructSetupCase::standard(5, 1.1e5, 1.0e-5);
    sc.inp.t[3] = 2.0e7;
    sc.inp.t[4] = 2.0e7;
    sc.inp.ln_t[3] = log(2.0e7);
    sc.inp.ln_t[4] = log(2.0e7);
    sc.inp.max_t_for_radaccel = 2.0e5;

    let kmax = sc
        .inp
        .call_legacy(&mut sc.out, true)
        .expect("setup_struct_info hu succeeds");

    assert_eq!(kmax, Some(2));
    assert_close("xm_face2", sc.out.xm_face[2], 2.0e28, 1.0e-12, 1.0e-12);
    assert!(sc.out.rad_accel_face[sc.inp.m + 2] > 0.0);
    assert_eq!(sc.out.g_rad[3 * sc.inp.nc + 2].to_bits(), 0.0_f64.to_bits());
    let want_4pir2rho =
        PI4 * sc.inp.r_face[1] * sc.inp.r_face[1] * sc.out.rho_face[1];
    assert_close(
        "four_pi_r2_rho_face",
        sc.out.four_pi_r2_rho_face[1],
        want_4pir2rho,
        1.0e-12,
        1.0e-12,
    );
}

#[test]
fn setup_struct_info_hot_outer_face_returns_none() {
    let mut sc = StructSetupCase::standard(4, 2.0e7, 1.0e-5);
    sc.inp.max_t_for_radaccel = 1.0e6;

    let kmax = sc
        .inp
        .call_legacy(&mut sc.out, true)
        .expect("hot outer face returns None");

    assert_eq!(kmax, None);
}

#[test]
fn setup_struct_info_smooth_typical_charge_preserves_charge_bounds() {
    let mut sc = StructSetupCase::standard(6, 1.1e5, 1.0e-5);
    sc.inp.nsmooth_typical_charge = 2;
    sc.inp.max_t_for_radaccel = 1.0e4;

    let kmax = sc
        .inp
        .call_legacy(&mut sc.out, false)
        .expect("smoothing typical charge succeeds");

    assert_eq!(kmax, None);
    for row in sc.out.z.chunks_exact(sc.inp.m) {
        assert_eq!(row[sc.inp.nc].to_bits(), (-1.0_f64).to_bits());
        assert!(row[..sc.inp.nc].iter().all(|&q| (0.5..=27.0).contains(&q)));
    }
}

#[test]
fn setup_struct_info_smooth_short_grid_returns_oob_error() {
    let mut sc = StructSetupCase::standard(2, 1.1e5, 1.0e-5);
    sc.inp.nsmooth_typical_charge = 1;

    let err = sc
        .inp
        .call_legacy(&mut sc.out, false)
        .expect_err("short grid triggers typical_charge oob guard");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn setup_struct_info_smooth_offset_two_zones_unsmoothed_ion_succeeds() {
    let mut sc = StructSetupCase::standard(3, 2.0e7, 1.0e-5);
    sc.inp.nzlo = 1;
    sc.inp.nzhi = 2;
    sc.inp.calculate_ionization = false;
    sc.inp.nsmooth_typical_charge = 1;
    sc.inp.max_t_for_radaccel = 1.0e6;
    sc.out.typical_charge[3] = 26.0;

    let kmax = sc
        .inp
        .call_legacy(&mut sc.out, false)
        .expect("nzlo > 0 with uncalculated ionization passes guard");
    assert_eq!(kmax, None);
    let want = 28.0 / 3.0;
    assert_close(
        "smoothed_tc1",
        sc.out.typical_charge[sc.inp.nc + 3],
        want,
        1.0e-12,
        1.0e-12,
    );
    assert_close(
        "smoothed_tc2",
        sc.out.typical_charge[2 * sc.inp.nc + 3],
        want,
        1.0e-12,
        1.0e-12,
    );
}

#[test]
fn setup_struct_info_hu_without_inputs_returns_invalid_input() {
    let mut sc = StructSetupCase::standard(4, 1.1e5, 1.0e-5);
    let err = sc
        .inp
        .call_legacy(&mut sc.out, false)
        .expect_err("missing hu inputs fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn setup_struct_info_with_radaccel_mombarg_without_inputs_returns_error() {
    let mut sc = StructSetupCase::standard(4, 1.1e5, 1.0e-5);
    sc.inp.op_mono.op_mono_method = String::from("mombarg");

    let err = sc
        .inp
        .call_with_mombarg(&mut sc.out, None)
        .expect_err("missing mombarg inputs fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn setup_struct_info_with_radaccel_mombarg_missing_emesh_returns_error() {
    let mut sc = StructSetupCase::standard(4, 1.1e5, 1.0e-5);
    sc.inp.op_mono.op_mono_method = String::from("mombarg");
    sc.inp.op_mono.emesh_data_for_op_mono_path =
        String::from("nonexistent_op_mono_master_grid_file.txt");
    let chem_id = [1_usize, 2, 3, 4];
    let xa = vec![0.25; sc.inp.nz * 4];
    let mombarg = RadAccelMombarg {
        species: 4,
        chem_id: &chem_id,
        xa: &xa,
        x: &sc.inp.x,
        a: &sc.inp.class_a,
        class_z: &sc.inp.class_z,
        l_face: &sc.inp.l_face,
        min_t_for_radaccel: sc.inp.min_t_for_radaccel,
        min_z_for_radaccel: sc.inp.min_z_for_radaccel,
        max_z_for_radaccel: sc.inp.max_z_for_radaccel,
    };

    let err = sc
        .inp
        .call_with_mombarg(&mut sc.out, Some(&mombarg))
        .expect_err("nonexistent emesh path returns MicrophysicsError");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
}

#[test]
fn setup_struct_info_invalid_op_mono_method_returns_invalid_input() {
    let mut sc = StructSetupCase::standard(4, 1.1e5, 1.0e-5);
    sc.inp.op_mono.op_mono_method = String::from("unknown_method");

    let err = sc
        .inp
        .call_with_mombarg(&mut sc.out, None)
        .expect_err("invalid op_mono_method fails");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_new_xa_rescales_species_isotopes_preserving_unity_sum() {
    let nz = 3_usize;
    let species = 3_usize;
    let nc = 2_usize;
    let m = 3_usize;
    let class = [0, 0, 1];
    let x_init = vec![0.8, 0.2, 0.8, 0.2, 0.8, 0.2];
    let x = vec![0.6, 0.4, 0.0, 0.6, 0.4, 0.0, 0.6, 0.4, 0.0];
    let mut xa = vec![0.5, 0.3, 0.2, 0.5, 0.3, 0.2, 0.5, 0.3, 0.2];

    set_new_xa(0, nz - 1, species, nc, m, &class, &x_init, &x, &mut xa)
        .expect("set_new_xa valid");

    for row in xa.chunks_exact(species) {
        let sum: f64 = row.iter().sum();
        assert_close("xa_row_sum", sum, 1.0, 1.0e-14, 1.0e-14);
        assert_close("xa_iso0", row[0], 0.375, 1.0e-12, 1.0e-12);
        assert_close("xa_iso1", row[1], 0.225, 1.0e-12, 1.0e-12);
        assert_close("xa_iso2", row[2], 0.4, 1.0e-12, 1.0e-12);
    }
}

#[test]
fn set_new_xa_non_positive_x_init_returns_convergence_failure() {
    let class = [0, 1];
    let x_init = [0.0, 1.0];
    let x = [0.5, 0.5, 0.0];
    let mut xa = [0.5, 0.5];

    let err = set_new_xa(0, 0, 2, 2, 3, &class, &x_init, &x, &mut xa)
        .expect_err("zero x_init fails");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}

#[test]
fn set_new_xa_zero_updated_sum_returns_convergence_failure() {
    let class = [0, 1];
    let x_init = [0.5, 0.5];
    let x = [0.0, 0.0, 0.0];
    let mut xa = [0.5, 0.5];

    let err = set_new_xa(0, 0, 2, 2, 3, &class, &x_init, &x, &mut xa)
        .expect_err("zero post-update xa sum fails");
    assert!(matches!(err, StarError::ConvergenceFailure(_)));
}
