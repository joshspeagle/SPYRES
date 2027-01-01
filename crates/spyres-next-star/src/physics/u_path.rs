// SPDX-License-Identifier: GPL-3.0-or-later
//! The structure rows with MESA's cell velocity `u` (`u_flag`, `#2225`):
//! five unknowns per zone (`ln rho`, `ln T`, `ln r`, `L`, `u`) and five
//! rows, formed from [`crate::riemann`]'s transcriptions.
//!
//! Rows of zone `k` (0-based from the surface), in the block positions of
//! the unknowns:
//!
//! - at `ln rho`: the radius row of face `k`, `u_face dt / r_start =
//!   expm1(ln r - ln r_start)` ([`crate::riemann::radius_row`]), with
//!   `u_face` from the HLLC problem across the face (`u_0` at the surface);
//! - at `ln T`: the outer temperature boundary at `k = 0` (the
//!   atmosphere's, as without `u`), the `dPrad/dm` temperature row at
//!   `k >= 1` ([`crate::riemann::dprad_dm_row`]);
//! - at `ln r`: the cell's volume, `r^3 = r_in^3 + 3 dm / (4 pi rho)`, as
//!   without `u`;
//! - at `L`: the total-energy row with the face work `A u_face P_face` and
//!   the cell's kinetic energy `u^2 / 2` (MESA drops `eps_grav` with
//!   `u_flag`, `star/private/hydro_energy.f90:394-397`);
//! - at `u`: the compression boundary at `k = 0`
//!   ([`crate::riemann::compression_bc`]), the cell momentum row at
//!   `k >= 1` ([`crate::riemann::dudt_row`]).
//!
//! The `dPrad/dm` row takes the radiative part of `L` at faces whose held
//! mixing type is convective. That class comes from the same
//! [`crate::mixinfo::MixTable`] (and singleton edit) that
//! [`crate::mixing::ConvectiveMixing`] builds for element mixing, published
//! through [`StarStructure::u_mix_classes`], with `cut_convection` applied
//! on top.
//! Departure from MESA (`#2205`, proposed): there `L_rad = K grad_T`, with
//! `K = L / grad_rad` formed from the face values
//! ([`crate::mlt::radiative_l_per_gradient`]). MESA takes `L gradT /
//! gradr` only where `gradr > 0` and `|gradr - gradT| > 1e-5 |gradr|`, and
//! the whole `L` elsewhere (`star/private/hydro_temperature.f90:83-90`).
//! Where `gradr > 0` the two agree (within `1e-5` where MESA's second test
//! fails, since `gradT` is then `gradr`). Where a face whose convection
//! coasts through a short step needs `L < 0`, MESA's row changes form with
//! the sign of `L`: the Newton iterates jump between the two forms and the
//! solve does not converge.
//!
//! The HLLC face of face `k` reads cells `k - 1` and `k`, so every row
//! stays on the three-zone stencil. The Jacobian is formed with dual
//! numbers over the three zones' five unknowns; this path runs only when
//! [`StarStructure::riemann`] is set, so the four-unknown path is
//! untouched.

use super::{
    face_in, face_mlt, failure, grey, t_tau_rows, Cell, CellData, RowError,
    StarStructure, ZoneConst,
};
use crate::consts::{FOUR_PI, G, LN10, YEAR};
use crate::dual::Dual;
use crate::mlt::{radiative_l_per_gradient, MixClass};
use crate::riemann::{
    compression_bc, cut_convection, dprad_dm_row, dudt_row, face_work,
    hllc_face_g, kinetic_rate, radius_row, radius_row_forced, ConvectionCuts,
    DpradFace, InnerFace, Side,
};
use crate::surface::{surface_pressure_of_row, Surface};
use crate::velocity;
use spyres_next_engine::assembly::AssemblyCtx;
use spyres_next_engine::error::{EngineError, MicroError, SolveError};
use spyres_next_engine::extras::Extras;
use spyres_next_engine::micro::Field;
use spyres_next_engine::state::{Layout, State, StructVar, VarClass};
use spyres_next_num::{BlockTridiagonal, MathPolicy, Plain, Real};

/// Unknowns per zone with `u`, in the dual numbers' slot order: `ln rho`,
/// `ln T`, `ln r`, `L`, `u`.
const NU: usize = 5;
/// Dual slots: three zones of [`NU`] unknowns.
const NSU: usize = 3 * NU;
type D15<P> = Dual<P, NSU>;

/// The run's `u_flag` settings (MESA controls of the same names).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Riemann {
    /// `use_compression_outer_BC`: the momentum row of cell 0 is the
    /// compression boundary.
    pub compression_bc: bool,
    /// `use_fixed_vsurf_outer_BC` paired with `fixed_vsurf` (`cm s^-1`,
    /// `hydro_eqns.f90:1103-1122`): `(u(1) - fixed_vsurf) / csound_start(1)`.
    pub fixed_vsurf: Option<f64>,
    /// `use_dPrad_dm_form_of_T_gradient_eqn`. Only this temperature row is
    /// provided with `u`.
    pub dprad_form: bool,
    /// `min_kap_for_dPrad_dm_eqn` (cm^2 g^-1).
    pub min_kap_for_dprad: f64,
    /// `max_logT_for_mlt`.
    pub max_log_t_for_mlt: f64,
    /// `velocity_logT_lower_bound`: below it (start `log T` of the cell)
    /// the radius row forces `u = 0`, while `dt` is below
    /// `max_dt_yrs_for_velocity_logT_lower_bound` years
    /// (`hydro_momentum.f90:561-564`).
    pub velocity_log_t_lower_bound: f64,
    /// `max_dt_yrs_for_velocity_logT_lower_bound` (yr).
    pub max_dt_yrs_for_velocity_log_t_lower_bound: f64,
    /// Hydro convection cuts (`turb_info.f90:181-208`).
    pub conv_cuts: ConvectionCuts,
}

impl Riemann {
    /// MESA's defaults (`star/defaults/controls.defaults`): no compression
    /// boundary, the `dlnT/dm` temperature row, `min_kap_for_dPrad_dm_eqn
    /// = 1d-4`, `max_logT_for_mlt = 99`, `velocity_logT_lower_bound =
    /// -1d99`, `max_dt_yrs_for_velocity_logT_lower_bound = 1d99`.
    pub const MESA_DEFAULTS: Self = Self {
        compression_bc: false,
        fixed_vsurf: None,
        dprad_form: false,
        min_kap_for_dprad: 1e-4,
        max_log_t_for_mlt: 99.0,
        velocity_log_t_lower_bound: -1e99,
        max_dt_yrs_for_velocity_log_t_lower_bound: 1e99,
        conv_cuts: ConvectionCuts {
            max_v_kms: 1.0e99,
            max_q: 1.0e99,
            max_v_div_cs: 1.0e99,
            max_abs_du_div_cs: 1.0e99,
        },
    };
}

/// Block positions of the five unknowns (and their rows).
#[derive(Debug, Clone, Copy)]
pub(super) struct OffsetsU {
    /// Positions in slot order `ln rho`, `ln T`, `ln r`, `L`, `u`.
    pos: [usize; NU],
    nb: usize,
}

impl OffsetsU {
    pub(super) fn of(layout: &Layout) -> Result<Self, SolveError> {
        let get = |v| layout.offset(VarClass::Structure(v));
        let vars = [
            StructVar::LnRho,
            StructVar::LnT,
            StructVar::LnR,
            StructVar::Lum,
            StructVar::CellVel,
        ];
        let mut pos = [0; NU];
        for (p, v) in pos.iter_mut().zip(vars) {
            *p = get(v).ok_or(SolveError::Shape {
                expected: NU,
                got: layout.n_vars(),
            })?;
        }
        Ok(Self {
            pos,
            nb: layout.block_size(),
        })
    }
}

/// A cell with its velocity and first adiabatic exponent.
#[derive(Debug, Clone, Copy)]
struct UCell<R> {
    c: Cell<R>,
    u: R,
    gamma1: R,
}

/// Cell `k` as plain values.
fn ucell_plain<P: MathPolicy>(
    cells: &CellData<'_>,
    u: &[f64],
    k: usize,
) -> UCell<Plain<P>> {
    UCell {
        c: cells.plain::<P>(k),
        u: Plain::new(u[k]),
        gamma1: Plain::new(cells.derived.eos.gamma1.val[k]),
    }
}

/// Cell `k` at stencil position `s` (0 outer neighbour, 1 own zone, 2
/// inner neighbour), with partials in the slots `s * NU + i`.
fn ucell_dual<P: MathPolicy>(
    cells: &CellData<'_>,
    u: &[f64],
    k: usize,
    s: usize,
) -> UCell<D15<P>> {
    let (sr, st) = (s * NU, s * NU + 1);
    let lift = |f: &Field| {
        D15::<P>::with_partials(
            f.val[k],
            &[sr, st],
            &[f.d_ln_rho[k], f.d_ln_t[k]],
        )
    };
    let d = cells.derived;
    let (e, er, et) = cells.eps(k);
    let trial = cells.trial;
    UCell {
        c: Cell {
            ln_rho: D15::var(trial.ln_rho[k], sr),
            ln_t: D15::var(trial.ln_t[k], st),
            ln_p: lift(&d.eos.ln_p),
            e: lift(&d.eos.e),
            grad_ad: lift(&d.eos.grad_ad),
            cp: lift(&d.eos.cp),
            chi_rho: lift(&d.eos.chi_rho),
            chi_t: lift(&d.eos.chi_t),
            kap: lift(&d.kap.kap),
            eps: D15::with_partials(e, &[sr, st], &[er, et]),
            ln_r: D15::var(trial.ln_r[k], s * NU + 2),
            lum: D15::var(trial.lum[k], s * NU + 3),
        },
        u: D15::var(u[k], s * NU + 4),
        gamma1: lift(&d.eos.gamma1),
    }
}

/// One zone's constants of the `u` rows, beyond [`ZoneConst`].
#[derive(Debug, Clone, Copy)]
struct UZone {
    /// The cell below's mass (g; 0 for the innermost cell).
    dm_in: f64,
    /// `G m` at face `k` and at face `k + 1` (`G M_center` below the
    /// innermost cell) (cm^3 s^-2).
    g_m: f64,
    g_m_in: f64,
    /// Mass inside face `k + 1` (g; `M_center` below the innermost cell).
    m_in: f64,
    u_start: f64,
    cs_start: f64,
    /// Start radius of face `k` at its mass coordinate (cm) and of face
    /// `k + 1` (the inner boundary's radius below the innermost cell).
    r_start: f64,
    r_start_in: f64,
    /// The change of `ln r` of face `k` over the step, resolved below the
    /// rounding of `ln r` (`None` outside a solve).
    dln: Option<f64>,
    /// The radius row forces `u = 0` at this face.
    force_zero: bool,
    /// [`crate::riemann::dudt_scale`] of the cell.
    scal: f64,
    /// Start `ln rho` of cells 0 and 1 (read at zone 0).
    ln_rho_start: (f64, f64),
    fixed_vsurf: Option<f64>,
    momentum_outer_bc: bool,
    /// Inner-face `fp_rot`, `d(fp_rot)/d(ln r)`, and reference `ln r`
    /// (`hydro_riemann.f90:305-315`, `hydro_eqns.f90:592-660`).
    rot_fp_in: Option<f64>,
    rot_fp_dlnr_in: f64,
    rot_ln_r_ref_in: f64,
    /// Set when the inner-face `w_div_wc_flag` solve fails (refuse try).
    w_div_wc_in_bad: bool,
    /// The held mixing type of face `k` is convective.
    convective: bool,
    /// `log T` of cell `k` (the iterate's, for MESA's `max_logT_for_mlt`).
    log_t: f64,
    /// RTI velocity-diffusion flows (`dudt_RTI_diffusion_factor * sig_RTI`,
    /// `g s^-1`) at outer and inner face (`0.0` when off).
    rti_sig_out: f64,
    rti_sig_in: f64,
    /// RTI energy-diffusion flows (`dedt_RTI_diffusion_factor * boost *
    /// sig_RTI`, `g s^-1`) at outer and inner face (`0.0` when off).
    rti_e_sig_out: f64,
    rti_e_sig_in: f64,
    /// RTI `u_face` density-diffusion kick coefficient
    /// (`dlnddt_RTI_diffusion_factor * eta_RTI / dm_bar`, `cm^2 g^-1`) at
    /// outer and inner face (`0.0` when off).
    rti_kick_out: f64,
    rti_kick_in: f64,
    /// Optional `(kap, dln_kap_dln_rho, dln_kap_dln_t)` from `other_kap` at
    /// `k == 0 && u_flag`.
    other_kap_override: Option<(f64, f64, f64)>,
}

impl StarStructure {
    /// The `u` rows' constants of zone `k`.
    fn u_zone<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        k: usize,
    ) -> UZone {
        let trial = ctx.trial;
        let nz = trial.n_zones();
        let inner = k + 1 < nz;
        let dt = ctx.dt;
        let m_in = if inner {
            self.m_face[k + 1] + trial.inner.m
        } else {
            trial.inner.m
        };
        let dln = (self.ln_r0.len() == nz).then(|| {
            let lo = OffsetsU::of(ctx.layout)
                .ok()
                .and_then(|o| ctx.low.get(k * o.nb + o.pos[2]))
                .copied()
                .unwrap_or(0.0);
            (trial.ln_r[k] - self.ln_r0[k]) + lo
        });
        let s = self.riemann.unwrap_or(super::RIEMANN_DEFAULT);
        let force_zero = self.ln_t_start[k] / LN10
            < s.velocity_log_t_lower_bound
            && dt < YEAR * s.max_dt_yrs_for_velocity_log_t_lower_bound;
        let (rot_fp_in, rot_fp_dlnr_in, w_div_wc_in_bad) = if inner {
            if let Some(r) = self
                .rotation
                .filter(|r| r.controls.w_div_wc_flag && r.gravity_correction)
            {
                if let (Some(j_rot), Some(m_f)) =
                    (trial.j_rot.as_deref(), self.m_face.get(k + 1))
                {
                    let cgrav = self.cgrav.get(k + 1).copied().unwrap_or(G);
                    match crate::rotation::solve_w_and_slopes::<P>(
                        P::exp(trial.ln_r[k + 1]),
                        *m_f + trial.inner.m,
                        j_rot[k + 1],
                        cgrav,
                        &r.controls,
                    ) {
                        Ok(ev) => (Some(ev.fp), ev.dfp_dlnr, false),
                        Err(msg) => {
                            crate::diag::set("w_div_wc", msg);
                            (None, 0.0, true)
                        }
                    }
                } else {
                    (self.rot_fp.get(k + 1).copied(), 0.0, false)
                }
            } else {
                (self.rot_fp.get(k + 1).copied(), 0.0, false)
            }
        } else {
            (None, 0.0, false)
        };
        UZone {
            dm_in: if inner { trial.dm[k + 1] } else { 0.0 },
            g_m: G * (self.m_face[k] + trial.inner.m),
            g_m_in: G * m_in,
            m_in,
            u_start: self.u_start[k],
            cs_start: self.cs_start[k],
            r_start: self.r_start[k],
            r_start_in: if inner {
                self.r_start[k + 1]
            } else {
                self.r_center_start
            },
            dln,
            force_zero,
            scal: crate::riemann::dudt_scale(
                dt,
                self.u_start[k],
                self.cs_start[k],
                self.e_start[k],
                k == 0,
            ),
            ln_rho_start: (
                self.ln_rho_start[0],
                self.ln_rho_start.get(1).copied().unwrap_or(f64::NAN),
            ),
            fixed_vsurf: self.riemann.and_then(|r| r.fixed_vsurf),
            convective: self.u_conv.get(k).copied().unwrap_or(false),
            log_t: trial.ln_t[k] / LN10,
            rti_sig_out: self.rti.map_or(0.0, |r| {
                if k > 0 {
                    r.dudt_diffusion_factor
                        * self.rti_sig.get(k).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            }),
            rti_sig_in: self.rti.map_or(0.0, |r| {
                if inner {
                    r.dudt_diffusion_factor
                        * self.rti_sig.get(k + 1).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            }),
            rti_e_sig_out: self.rti.map_or(0.0, |r| {
                if k > 0 && r.dedt_diffusion_factor > 0.0 {
                    let mut fac = r.dedt_diffusion_factor;
                    if inner
                        && self.rti_alpha.get(k).copied().unwrap_or(0.0)
                            > 1.0e-10
                    {
                        let e_min = self.e_start[k + 1]
                            .min(self.e_start[k])
                            .min(self.e_start[k - 1]);
                        if e_min > 0.0 && e_min < 5.0 * r.energy_floor {
                            fac *= 1.0 + (5.0 * r.energy_floor - e_min) / e_min;
                        }
                    }
                    fac * self.rti_sig.get(k).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            }),
            rti_e_sig_in: self.rti.map_or(0.0, |r| {
                if inner && r.dedt_diffusion_factor > 0.0 {
                    let mut fac = r.dedt_diffusion_factor;
                    if k > 0
                        && self.rti_alpha.get(k).copied().unwrap_or(0.0)
                            > 1.0e-10
                    {
                        let e_min = self.e_start[k + 1]
                            .min(self.e_start[k])
                            .min(self.e_start[k - 1]);
                        if e_min > 0.0 && e_min < 5.0 * r.energy_floor {
                            fac *= 1.0 + (5.0 * r.energy_floor - e_min) / e_min;
                        }
                    }
                    fac * self.rti_sig.get(k + 1).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            }),
            momentum_outer_bc: self.momentum_outer_bc,
            rti_kick_out: self.rti.map_or(0.0, |r| {
                if k > 0 && r.dlnddt_diffusion_factor > 0.0 && dt > 0.0 {
                    let dm_bar = 0.5 * (trial.dm[k - 1] + trial.dm[k]);
                    let eta = self.rti_eta.get(k).copied().unwrap_or(0.0);
                    if eta > 0.0 && dm_bar > 0.0 {
                        r.dlnddt_diffusion_factor * eta / dm_bar
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }),
            rti_kick_in: self.rti.map_or(0.0, |r| {
                if inner && r.dlnddt_diffusion_factor > 0.0 && dt > 0.0 {
                    let dm_bar = 0.5 * (trial.dm[k] + trial.dm[k + 1]);
                    let eta = self.rti_eta.get(k + 1).copied().unwrap_or(0.0);
                    if eta > 0.0 && dm_bar > 0.0 {
                        r.dlnddt_diffusion_factor * eta / dm_bar
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }),
            rot_fp_in,
            rot_fp_dlnr_in,
            rot_ln_r_ref_in: if inner { trial.ln_r[k + 1] } else { 0.0 },
            w_div_wc_in_bad,
            other_kap_override: if k == 0 {
                self.other_kap.as_ref().and_then(|slot| {
                    let x_h1 = self.h1_idx.map_or(0.0, |i| trial.x.get(i, 0));
                    let cgrav = self.cgrav.first().copied().unwrap_or(G);
                    (slot.0)(&crate::hooks::OtherKapView {
                        k: 0,
                        u_flag: true,
                        u: self.u_start[0],
                        cgrav,
                        m: self.m_face[0] + trial.inner.m,
                        r: self.r_start[0],
                        x_h1,
                    })
                })
            } else {
                None
            },
        }
    }

    /// Residual and, when `jac` is given, Jacobian rows of `ctx.zones`
    /// with `u` (module doc).
    pub(super) fn u_assemble<P: MathPolicy, E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        net: &spyres_next_engine::micro::NetOut,
        mix_heat: &[f64],
        face_slopes: &[crate::mix_heat::FaceMixSlope],
        f: Option<&mut [f64]>,
        jac: Option<&mut BlockTridiagonal>,
    ) -> Result<(), SolveError> {
        let o = OffsetsU::of(ctx.layout)?;
        let trial = ctx.trial;
        let nz = trial.n_zones();
        let s = self.riemann.ok_or(SolveError::Shape {
            expected: NU,
            got: ctx.layout.n_vars(),
        })?;
        let u = trial.u.as_deref().ok_or(SolveError::Micro(
            MicroError::OutOfDomain {
                provider: "u_flag rows without the cell velocity u",
                zone: 0,
            },
        ))?;
        if u.len() != nz
            || self.u_start.len() != nz
            || self.cs_start.len() != nz
        {
            return Err(SolveError::Shape {
                expected: nz,
                got: u.len().min(self.u_start.len()).min(self.cs_start.len()),
            });
        }
        let cells = CellData {
            trial,
            derived: ctx.derived,
            net: Some(net),
            eps_neu_start: self.neu_start_slice(nz)?,
        };
        let mut f = f;
        let mut jac = jac;
        for k in ctx.zones.clone() {
            let z = self.zone_const_at::<P, E>(ctx, mix_heat, k);
            let uz = self.u_zone::<P, E>(ctx, k);
            if let Some(jac) = jac.as_deref_mut() {
                let rows = u_zone_rows(
                    &z,
                    &uz,
                    &s,
                    (k > 0).then(|| ucell_dual::<P>(&cells, u, k - 1, 0)),
                    ucell_dual::<P>(&cells, u, k, 1),
                    (k + 1 < nz).then(|| ucell_dual::<P>(&cells, u, k + 1, 2)),
                    ctx.extras,
                )
                .map_err(|e| failure(e, k))?;
                for (row, r) in rows.iter().enumerate() {
                    let pos = o.pos[row];
                    if let Some(f) = f.as_deref_mut() {
                        f[k * o.nb + pos] += r.val();
                    }
                    for (slot, d) in r.d.iter().enumerate() {
                        if *d == 0.0 {
                            continue;
                        }
                        let (zone, var) = (slot / NU, slot % NU);
                        let idx = jac.index(k, pos, o.pos[var]);
                        match zone {
                            0 => jac.lower[idx] += d,
                            1 => jac.diag[idx] += d,
                            _ => jac.upper[idx] += d,
                        }
                    }
                }
            } else if let Some(f) = f.as_deref_mut() {
                let rows = u_zone_rows(
                    &z,
                    &uz,
                    &s,
                    (k > 0).then(|| ucell_plain::<P>(&cells, u, k - 1)),
                    ucell_plain::<P>(&cells, u, k),
                    (k + 1 < nz).then(|| ucell_plain::<P>(&cells, u, k + 1)),
                    ctx.extras,
                )
                .map_err(|e| failure(e, k))?;
                for (row, r) in rows.iter().enumerate() {
                    f[k * o.nb + o.pos[row]] += r.val();
                }
            }
        }
        if let Some(jac) = jac {
            self.add_burn_neighbours(ctx, jac, (o.pos[0], o.pos[1], o.pos[3]));
            self.add_mix_heat_face_slopes(
                ctx,
                jac,
                face_slopes,
                (o.pos[0], o.pos[1], o.pos[3]),
            );
        }
        self.latch_faces::<P, E>(ctx)
    }

    /// With `u`, sets each cell's `u` weight in the Newton norm to MESA's
    /// `1 / (0.1 cs_start + |u|)` on the solver's scaled correction
    /// `du / max(1, |u_start|)` (`star/private/solver_support.f90:352-356`,
    /// `include_u_in_correction_limits`), relative to the engine's `ln r`
    /// weight of 1, which stands for MESA's `1 / max(1, |ln r_start|)`
    /// (the convention of [`crate::velocity::newton_weight`]).
    pub(super) fn u_weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        if self.riemann.is_none() {
            return;
        }
        let Some(o) = layout.offset(VarClass::Structure(StructVar::CellVel))
        else {
            return;
        };
        let nb = layout.block_size();
        let nz = self
            .u_start
            .len()
            .min(self.cs_start.len())
            .min(self.ln_r_start.len());
        for k in 0..nz {
            let i = k * nb + o;
            let (Some(xi), Some(wi)) = (x.get(i), w.get_mut(i)) else {
                break;
            };
            let scale_r = self.ln_r_start[k].abs().max(1.0);
            let scale_u = self.u_start[k].abs().max(1.0);
            *wi = scale_r
                / (scale_u
                    * (velocity::WEIGHT_CS_FRACTION * self.cs_start[k]
                        + xi.abs()));
        }
    }

    /// With [`Self::riemann`], the faces whose held mixing type is
    /// convective ([`Self::u_conv`]).
    pub(super) fn prepare_u<P: MathPolicy>(
        &mut self,
        start: &State,
    ) -> Result<(), EngineError> {
        self.u_conv.clear();
        if self.riemann.is_some() {
            self.check_u_try(start.n_zones())?;
            // Read the mixing class published by `ConvectiveMixing::form`
            // after all mixing-table and singleton edits, with velocity cuts
            // applied on top. No fallback to raw `row_faces`.
            let nz = start.n_zones();
            let slot = self.u_mix_classes.as_ref().ok_or_else(|| {
                EngineError::Component {
                    component: "star-structure",
                    message: "u_flag: mixing table classes slot was not wired"
                        .into(),
                }
            })?;
            let classes = slot
                .lock()
                .map_err(|_| EngineError::Component {
                    component: "star-structure",
                    message: "u_flag: mixing table classes lock poisoned"
                        .into(),
                })?
                .clone();
            if classes.len() != nz {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "u_flag: mixing table classes missing or wrong length \
                         (got {}, expected {nz})",
                        classes.len()
                    ),
                });
            }
            if self.m_face.len() < nz
                || self.cs_start.len() < nz
                || self.u_start.len() < nz
            {
                return Err(EngineError::Component {
                    component: "star-structure",
                    message: format!(
                        "u_flag: start arrays too short for nz={nz} \
                         (m_face={}, cs_start={}, u_start={})",
                        self.m_face.len(),
                        self.cs_start.len(),
                        self.u_start.len()
                    ),
                });
            }
            let xmstar = self.m_face.first().copied().unwrap_or(1.0).max(1e-99);
            let cuts = self
                .riemann
                .map_or_else(ConvectionCuts::default, |r| r.conv_cuts);
            self.u_conv.push(false);
            let mut n_cut = 0_usize;
            self.u_conv.extend(classes.iter().enumerate().skip(1).map(
                |(k, &cls)| {
                    let q_k = self.m_face[k] / xmstar;
                    let cs_k = self.cs_start[k];
                    if cls != MixClass::Convective {
                        return false;
                    }
                    if cut_convection(k, q_k, &self.u_start, cs_k, true, cuts) {
                        n_cut += 1;
                        return false;
                    }
                    true
                },
            ));
            if n_cut > self.max_conv_cut_faces {
                self.max_conv_cut_faces = n_cut;
                eprintln!(
                    "conv_cut_peak: model={} cut_faces={n_cut} max_v_kms={} max_v_div_cs={}",
                    start.model_number, cuts.max_v_kms, cuts.max_v_div_cs
                );
            }
        }
        self.rti_sig.clear();
        self.rti_eta.clear();
        self.rti_alpha.clear();
        if let Some(ctl) = self.rti {
            let nz = start.n_zones();
            let v_arr = start.u.as_deref().or(start.vel.as_deref());
            if let (Some(v_arr), Some(derived)) =
                (v_arr, self.u_derived_start.as_ref())
            {
                let peos: Vec<f64> = derived
                    .eos
                    .ln_p
                    .val
                    .iter()
                    .map(|x| spyres_math::exp(*x))
                    .collect();
                let alpha0 = crate::rti::load_alpha(start);
                let dpdr_drhodr = crate::rti::dpdr_drhodr_info(
                    start,
                    &self.cs_start,
                    &peos,
                    v_arr,
                    &alpha0,
                    &ctl,
                );
                let mix = crate::rti::set_rti_mixing_info(
                    start,
                    &self.cs_start,
                    v_arr,
                    &alpha0,
                    self.rti_h1_idx,
                    self.dt_try,
                    (self.rti_mix_factor, self.rti_sig_term_limit),
                    &ctl,
                )
                .map_err(|e| EngineError::Component {
                    component: "star-rti",
                    message: e.to_string(),
                })?;
                let alpha_next = if self.dt_try > 0.0 {
                    crate::rti::solve_alpha_rti(
                        start,
                        &self.cs_start,
                        &dpdr_drhodr,
                        &mix.sig,
                        &alpha0,
                        self.dt_try,
                        &ctl,
                    )
                    .map_err(|e| {
                        EngineError::Component {
                            component: "star-rti",
                            message: e.to_string(),
                        }
                    })?
                } else {
                    alpha0
                };
                if let Some(slot) = &self.rti_eta_slot {
                    if let Ok(mut g) = slot.lock() {
                        g.clone_from(&mix.eta);
                    }
                }
                if let Some(slot) = &self.rti_alpha_slot {
                    if let Ok(mut g) = slot.lock() {
                        g.clone_from(&alpha_next);
                    }
                }
                debug_assert_eq!(mix.sig.len(), nz);
                self.rti_sig = mix.sig;
                self.rti_eta = mix.eta;
                self.rti_alpha = alpha_next;
            }
        }
        Ok(())
    }

    /// The `u` path's checks at the start of a solve: the run's settings
    /// are ones this path provides, and the try is one it can take.
    pub(super) fn check_u_try(&self, nz: usize) -> Result<(), EngineError> {
        let Some(s) = self.riemann else {
            return Ok(());
        };
        let bad = |message: String| EngineError::Component {
            component: "star-structure",
            message,
        };
        if !s.compression_bc
            && s.fixed_vsurf.is_none()
            && !self.momentum_outer_bc
        {
            return Err(bad(
                "u_flag is provided only with use_compression_outer_BC, \
                 use_fixed_vsurf_outer_BC, or use_momentum_outer_BC (#2225)"
                    .into(),
            ));
        }
        if !s.dprad_form {
            return Err(bad("u_flag is provided only with \
                 use_dPrad_dm_form_of_T_gradient_eqn (#2225)"
                .into()));
        }
        if self.energy_form != super::EnergyForm::TotalEnergy {
            return Err(bad(format!(
                "u_flag takes the total-energy form (MESA drops eps_grav, \
                 hydro_energy.f90:394-397); this try takes {:?}",
                self.energy_form
            )));
        }
        if self.time_scheme != super::TimeScheme::BackwardEuler {
            return Err(bad("u_flag needs backward Euler".into()));
        }
        if self.total_work != super::TotalWork::EndPressure {
            return Err(bad(
                "u_flag takes MESA's face work A u_face P_face, not the \
                 swept-volume or time-centred work"
                    .into(),
            ));
        }
        if !self.v_start.is_empty() {
            return Err(bad("u_flag with face velocities (v_flag)".into()));
        }
        if self.u_start.len() != nz || self.cs_start.len() != nz {
            return Err(bad(format!(
                "start velocities u for {} cells, the trial has {nz}",
                self.u_start.len()
            )));
        }
        if nz < 2 {
            return Err(bad("u_flag needs at least two cells".into()));
        }
        if !matches!(
            self.surface,
            Surface::Grey | Surface::TTau(_) | Surface::Table(_)
        ) {
            return Err(bad(
                "u_flag is provided with the grey, T_tau and table \
                 atmospheres"
                    .into(),
            ));
        }
        if !self.eps_mdot.is_empty() {
            return Err(bad("u_flag with eps_mdot".into()));
        }
        Ok(())
    }
}

/// The five rows of zone `k` with `u` (module doc), in slot order:
/// radius, temperature, volume, energy, momentum.
#[allow(clippy::too_many_lines)]
fn u_zone_rows<R: Real, E: Extras>(
    z: &ZoneConst,
    uz: &UZone,
    s: &Riemann,
    out: Option<UCell<R>>,
    own: UCell<R>,
    inn: Option<UCell<R>>,
    _extras: &E,
) -> Result<[R; NU], RowError> {
    if z.w_div_wc_bad || uz.w_div_wc_in_bad {
        return Err(RowError::WDivWc);
    }
    let c = R::cst;
    let mut cell = own.c;
    if out.is_none() {
        if let Some((kap, dln_d, dln_t)) = uz.other_kap_override {
            cell.kap = c(kap)
                + (cell.ln_rho - c(cell.ln_rho.val())) * c(kap * dln_d)
                + (cell.ln_t - c(cell.ln_t.val())) * c(kap * dln_t);
        }
    }
    let rho = cell.ln_rho.exp();
    let p = cell.ln_p.exp();
    let r = cell.ln_r.exp();
    let side = |x: &UCell<R>, dm: f64| Side {
        u: x.u,
        rho: x.c.ln_rho.exp(),
        p: x.c.ln_p.exp(),
        gamma1: x.gamma1,
        dm,
    };
    let fp_factor =
        |ln_r: R, fp_held: Option<f64>, fp_dlnr: f64, ln_r_ref: f64| -> R {
            match fp_held {
                Some(fp) if fp_dlnr == 0.0 => c(fp),
                Some(fp) => c(fp) + (ln_r - c(ln_r_ref)) * c(fp_dlnr),
                None => c(1.0),
            }
        };
    let g_m_ad = c(uz.g_m) * fp_factor(cell.ln_r, z.fp, z.fp_dlnr, z.ln_r_ref);
    // Face k: the HLLC problem with the cell above, or the surface cell's
    // own `u` and pressure (`hydro_riemann.f90:337-341`).
    let (mut u_face, p_face) = match &out {
        None => (own.u, p),
        Some(o) => hllc_face_g(side(&own, z.dm), side(o, z.dm_out), r, g_m_ad)
            .map_err(|_| RowError::Riemann)?,
    };
    if let Some(o) = &out {
        if uz.rti_kick_out != 0.0 {
            let area = c(FOUR_PI) * r * r;
            u_face =
                u_face + c(uz.rti_kick_out) * area * (rho - o.c.ln_rho.exp());
        }
    }
    // Face k + 1, from this cell and the one below.
    let inner_face = match &inn {
        None => None,
        Some(i) => {
            let r_in = i.c.ln_r.exp();
            let g_m_in_ad = c(uz.g_m_in)
                * fp_factor(
                    i.c.ln_r,
                    uz.rot_fp_in,
                    uz.rot_fp_dlnr_in,
                    uz.rot_ln_r_ref_in,
                );
            let (mut uf, pf) = hllc_face_g(
                side(i, uz.dm_in),
                side(&own, z.dm),
                r_in,
                g_m_in_ad,
            )
            .map_err(|_| RowError::Riemann)?;
            if uz.rti_kick_in != 0.0 {
                let area_in = c(FOUR_PI) * r_in * r_in;
                uf =
                    uf + c(uz.rti_kick_in) * area_in * (i.c.ln_rho.exp() - rho);
            }
            Some((uf, pf, r_in, g_m_in_ad))
        }
    };
    // Radius row of face k.
    let motion = if uz.force_zero {
        radius_row_forced(own.u, uz.cs_start)
    } else {
        let dr_div_r0 = match uz.dln {
            Some(d) => velocity::expm1(cell.ln_r - c(cell.ln_r.val()) + c(d)),
            None => r / c(uz.r_start) - c(1.0),
        };
        radius_row(u_face, z.dt, uz.r_start, dr_div_r0)
    };
    // Volume row, as without `u`.
    let volume = super::volume_row(z, cell.ln_r, inn.map(|i| i.c.ln_r), rho);
    // Energy row: de/dt, the kinetic and potential energies and the work.
    let l_in = inn.map_or(c(z.l_center), |i| i.c.lum);
    let de_dt = (c(z.e_start) - cell.e) / c(z.dt);
    let dke = kinetic_rate(own.u, uz.u_start, z.dt);
    let dr = r - c(uz.r_start);
    let mut dpe = c(0.5 * G * z.m_face) * dr / (r * c(uz.r_start));
    let w_out = face_work(r, u_face, p_face);
    let mut w_in = c(0.0);
    if let Some((uf, pf, r_in, _)) = inner_face {
        let dr_in = r_in - c(uz.r_start_in);
        dpe = dpe + c(0.5 * G * uz.m_in) * dr_in / (r_in * c(uz.r_start_in));
        w_in = face_work(r_in, uf, pf);
    } else if z.inner_work != 0.0 {
        // Inner moving-boundary work (`hydro_energy.f90:643`):
        // `4 pi r_center^2 Peos_start(nz) v_center`.
        w_in = c(z.inner_work);
    }
    let eps_grav = de_dt - dke - (dpe / c(z.dt) + (w_out - w_in) / c(z.dm));
    // MESA calls `other_energy` once before the solve and holds `extra_heat`
    // with no partials (`star/private/evolve.f90:1649`).
    let extra = c(z.extra_heat_held);
    let extra = if z.eps_diffusion == 0.0 {
        extra
    } else {
        extra + c(z.eps_diffusion)
    };
    let extra = if z.irradiation_heat == 0.0 {
        extra
    } else {
        extra + c(z.irradiation_heat)
    };
    // RTI internal-energy diffusion (`hydro_energy.f90:312-352`).
    let extra = if uz.rti_e_sig_out != 0.0 || uz.rti_e_sig_in != 0.0 {
        let e_in = inn.map_or(c(0.0), |i| i.c.e);
        let e_out = out.map_or(c(0.0), |o| o.c.e);
        let eps_in = c(uz.rti_e_sig_in) * (e_in - cell.e) / c(z.dm);
        let eps_out = c(uz.rti_e_sig_out) * (cell.e - e_out) / c(z.dm);
        extra + (eps_in - eps_out)
    } else {
        extra
    };
    let energy = (cell.lum
        - l_in
        - c(z.mix_heat)
        - c(z.dm) * (cell.eps + extra + eps_grav))
        / c(z.l_scale);
    // Temperature row and momentum row.
    let (temperature, momentum) = match &out {
        None => {
            let (p_surf, t_bc) = match z.surface {
                Surface::Grey => {
                    let r2 = (c(2.0) * cell.ln_r).exp();
                    let half = if z.surface_half_cell && !uz.momentum_outer_bc {
                        z.dm
                    } else {
                        0.0
                    };
                    let tau = c(2.0 / 3.0)
                        + cell.kap * c(half / (2.0 * FOUR_PI)) / r2;
                    let bc = grey(z.mass, cell.ln_r, cell.lum, cell.kap, tau);
                    (bc.ln_p.exp(), cell.ln_t - bc.ln_t)
                }
                _ if uz.momentum_outer_bc => {
                    super::t_tau_surf_p_and_t_res(z, &cell, rho, p)?
                }
                _ => {
                    let (p_res, t_res) = t_tau_rows(z, &cell, rho, p)?;
                    (surface_pressure_of_row(cell.ln_p, p_res), t_res)
                }
            };
            let mom_bc = if uz.momentum_outer_bc {
                // `do_surf_Riemann_dudt_eqn` (`hydro_eqns.f90:1076`,
                // `hydro_riemann.f90:52-58`).
                let mut m = dudt_row(
                    (p_surf, r, g_m_ad),
                    inner_face.map(|(_, pf, r_in, g_m)| InnerFace {
                        p_face: pf,
                        r: r_in,
                        g_m,
                    }),
                    p,
                    z.dm,
                    (own.u, uz.u_start),
                    z.dt,
                    uz.scal,
                );
                if uz.rti_sig_in != 0.0 {
                    let u_p1 = inn.map_or(c(0.0), |i| i.u);
                    let diff = -c(uz.rti_sig_in) * (own.u - u_p1);
                    m = m + c(uz.scal) * diff / c(z.dm);
                }
                m
            } else {
                match uz.fixed_vsurf {
                    // `set_fixed_vsurf_outer_BC` (`hydro_eqns.f90:1103-1122`).
                    Some(v_fixed) => (own.u - c(v_fixed)) / c(uz.cs_start),
                    None => {
                        let (lr0, lr1) = uz.ln_rho_start;
                        let inn_ln_rho =
                            inn.map_or(c(f64::NAN), |i| i.c.ln_rho);
                        compression_bc(
                            (cell.ln_rho, lr0),
                            (inn_ln_rho, lr1),
                            z.dt,
                        )
                    }
                }
            };
            (t_bc, mom_bc)
        }
        Some(o) => {
            let (t_out, t_own) = (o.c.ln_t.exp(), cell.ln_t.exp());
            let face =
                face_in(&o.c, &cell, t_out, t_own, z.dm_out, z.dm, z.m_face)
                    .with_gradr_factor(z.gradr_factor)
                    .with_starspot(z.starspot_face);
            let (fc, _) = face_mlt(&face, z, z.tdc.as_ref(), cell.ln_t)?;
            // Departure from MESA (`#2205`, proposed; module doc).
            let l_rad = if uz.convective && uz.log_t <= s.max_log_t_for_mlt {
                radiative_l_per_gradient(&face) * fc.grad_t
            } else {
                cell.lum
            };
            let alfa = z.dm_out / (z.dm_out + z.dm);
            let temperature = dprad_dm_row(
                DpradFace {
                    l_rad,
                    r,
                    kap: cell.kap,
                    kap_out: o.c.kap,
                    t: t_own,
                    t_out,
                },
                (z.dm_out, z.dm),
                alfa,
                z.e_start * z.rho_start,
                s.min_kap_for_dprad,
            );
            let mut momentum = dudt_row(
                (p_face, r, g_m_ad),
                inner_face.map(|(_, pf, r_in, g_m)| InnerFace {
                    p_face: pf,
                    r: r_in,
                    g_m,
                }),
                p,
                z.dm,
                (own.u, uz.u_start),
                z.dt,
                uz.scal,
            );
            // RTI velocity diffusion (`hydro_riemann.f90:258-283`).
            if uz.rti_sig_out != 0.0 || uz.rti_sig_in != 0.0 {
                let u_p1 = inn.map_or(c(0.0), |i| i.u);
                let diff = c(uz.rti_sig_out) * (o.u - own.u)
                    - c(uz.rti_sig_in) * (own.u - u_p1);
                momentum = momentum + c(uz.scal) * diff / c(z.dm);
            }
            (temperature, momentum)
        }
    };
    Ok([motion, temperature, volume, energy, momentum])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u_zone_rows_refuses_try_when_w_div_wc_solve_failed() {
        let z = ZoneConst {
            dm: 1.0,
            dm_out: 1.0,
            m_face: 1.0,
            mass: 1.0,
            r3_center: 0.0,
            l_center: 0.0,
            ln_r_center_hi: 0.0,
            ln_r_lo_own: 0.0,
            ln_r_lo_in: 0.0,
            inner_work: 0.0,
            e_start: 1.0,
            rho_start: 1.0,
            p_start: None,
            total: None,
            eps_grav_start: None,
            vel: None,
            dt: 1.0,
            l_scale: 1.0,
            eps_mdot: 0.0,
            mix_heat: 0.0,
            conv: crate::mlt::Convection {
                alpha: 2.0,
                criterion: crate::mlt::Criterion::Schwarzschild,
                schwarzschild_small_d_limit: None,
                henyey_y: crate::mlt::HENYEY_Y,
                henyey_nu: crate::mlt::HENYEY_NU,
                option: crate::mlt::MltOption::Henyey,
                zeta_form: crate::mlt::ZetaForm::Identity,
            },
            glc: 0.0,
            eps_diffusion: 0.0,
            cgrav: G,
            irradiation_heat: 0.0,
            entropy_heat: 0.0,
            extra_heat_held: 0.0,
            relax_extra_heat: 0.0,
            kap_start_surface: 1.0,
            surface_half_cell: false,
            momentum_outer_bc: false,
            surface: Surface::ConstantPt {
                ln_p: 0.0,
                ln_t: 0.0,
            },
            atm: super::super::ZoneAtm {
                point: None,
                table: None,
            },
            tdc: None,
            sticky: false,
            masked: None,
            fp: None,
            fp_dlnr: 0.0,
            gradr_factor: 1.0,
            gradr_dlnr: 0.0,
            ln_r_ref: 0.0,
            w_div_wc_bad: false,
            starspots: None,
            starspot_face: None,
            phot: 1.0,
            excess: None,
            gradt_fraction: None,
            mlt_pturb_factor: 0.0,
            mlt_vc_old: 0.0,
            mlt_vc_old_in: 0.0,
            include_mlt_pturb_in_thermo: false,
            gamma1_face: 1.0,
        };
        let uz = UZone {
            dm_in: 1.0,
            g_m: 1.0,
            g_m_in: 1.0,
            m_in: 1.0,
            u_start: 0.0,
            cs_start: 1.0,
            r_start: 1.0,
            r_start_in: 1.0,
            dln: None,
            force_zero: false,
            scal: 1.0,
            ln_rho_start: (0.0, 0.0),
            fixed_vsurf: None,
            momentum_outer_bc: false,
            rot_fp_in: None,
            rot_fp_dlnr_in: 0.0,
            rot_ln_r_ref_in: 0.0,
            w_div_wc_in_bad: true,
            convective: false,
            log_t: 7.0,
            rti_sig_out: 0.0,
            rti_sig_in: 0.0,
            rti_e_sig_out: 0.0,
            rti_e_sig_in: 0.0,
            rti_kick_out: 0.0,
            rti_kick_in: 0.0,
            other_kap_override: None,
        };
        let p = |v: f64| Plain::<spyres_next_num::Exact>::new(v);
        let c = Cell {
            ln_rho: p(0.0),
            ln_t: p(16.0),
            ln_p: p(1.0),
            e: p(1.0),
            grad_ad: p(0.4),
            cp: p(1.0),
            chi_rho: p(1.0),
            chi_t: p(1.0),
            kap: p(1.0),
            eps: p(0.0),
            ln_r: p(23.0),
            lum: p(1.0),
        };
        let own = UCell {
            c,
            u: p(0.0),
            gamma1: p(1.4),
        };
        let res = u_zone_rows(
            &z,
            &uz,
            &super::super::RIEMANN_DEFAULT,
            None,
            own,
            None,
            &spyres_next_engine::extras::NoExtras,
        );
        assert!(matches!(res, Err(RowError::WDivWc)));
    }

    fn make_test_u_structure(nz: usize) -> (StarStructure, State) {
        use std::sync::Arc;

        let net = Arc::new(
            crate::species::StarNetwork::from_name("basic.net")
                .expect("basic.net"),
        );
        let eos = spyres_next_micro::OracleEos::new(
            spyres_next_micro::species_of_net("basic.net")
                .expect("species")
                .into_iter()
                .map(|s| s.chem_id)
                .collect(),
        );
        let conv = crate::mlt::Convection {
            alpha: 2.0,
            criterion: crate::mlt::Criterion::Schwarzschild,
            schwarzschild_small_d_limit: None,
            henyey_y: crate::mlt::HENYEY_Y,
            henyey_nu: crate::mlt::HENYEY_NU,
            option: crate::mlt::MltOption::Henyey,
            zeta_form: crate::mlt::ZetaForm::Identity,
        };
        let mut s = StarStructure::new(conv, net, eos);
        s.riemann = Some(super::super::Riemann {
            compression_bc: true,
            dprad_form: true,
            ..super::super::RIEMANN_DEFAULT
        });
        s.energy_form = super::super::EnergyForm::TotalEnergy;
        s.time_scheme = super::super::TimeScheme::BackwardEuler;
        s.total_work = super::super::TotalWork::EndPressure;
        s.m_face = (0..nz).map(|k| ((nz - k) as f64) * 2.0e32).collect();
        s.cs_start = vec![1.0e7; nz];
        s.u_start = vec![0.0; nz];
        s.e_start = vec![1.0e15; nz];
        s.rho_start = vec![1.0; nz];
        s.dt_try = 1.0;
        let start = State {
            dm: vec![2.0e32; nz],
            u: Some(vec![0.0; nz]),
            ..State::default()
        };
        (s, start)
    }

    #[test]
    fn u_conv_uses_mix_table_and_clears_singleton_convective_glitch() {
        use std::sync::{Arc, Mutex};

        let nz = 5;
        // Single convective face k = 2 sandwiched between radiative faces.
        let mut table = crate::mixinfo::MixTable {
            d: vec![0.0, 0.0, 1.0e12, 0.0, 0.0],
            cdc: vec![0.0, 0.0, 1.0e34, 0.0, 0.0],
            conv_vel: vec![0.0, 0.0, 1.0e5, 0.0, 0.0],
            class: vec![
                MixClass::None,
                MixClass::None,
                MixClass::Convective,
                MixClass::None,
                MixClass::None,
            ],
            floor_only: vec![false; nz],
            cz_bdy_dq: vec![0.0; nz],
            gradr: vec![0.5; nz],
            grad_t: vec![0.5, 0.5, 0.25, 0.5, 0.5],
            grad_l: vec![0.4; nz],
            grada: vec![0.4; nz],
            scale_height: vec![1.0e10; nz],
            mixing_length: vec![1.0e10; nz],
            alpha_mlt: vec![2.0; nz],
            r: vec![5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10],
            rho: vec![1.0; nz],
            ln_t: vec![16.0; nz],
            peos: vec![1.0e14; nz],
            ln_peos: vec![14.0 * LN10; nz],
            ln_d: vec![0.0; nz],
            grav: vec![1.0e4; nz],
            q: vec![1.0, 0.8, 0.6, 0.4, 0.2],
            dq: vec![0.2; nz],
            m: vec![1.0e33, 8.0e32, 6.0e32, 4.0e32, 2.0e32],
            x: vec![0.7; nz],
            y: vec![0.28; nz],
            cgrav: Vec::new(),
            m_center: 0.0,
            xmstar: 1.0e33,
            r_center: 0.0,
            mixing_length_alpha: 2.0,
        };
        table
            .remove_glitches(&crate::glitches::Glitches::default())
            .expect("remove_glitches");
        assert_eq!(table.class[2], MixClass::None);

        let slot = Arc::new(Mutex::new(table.class.clone()));
        let (mut s, start) = make_test_u_structure(nz);
        s.u_mix_classes = Some(Arc::clone(&slot));
        s.prepare_u::<spyres_next_num::Exact>(&start)
            .expect("prepare_u reads MixTable classes");
        assert!(!s.u_conv[2], "singleton glitch must be radiative in u_conv");

        // With u_conv[2] == false, the dPrad/dm temperature row takes L_rad = L.
        let z = ZoneConst {
            dm: 2.0e32,
            dm_out: 2.0e32,
            m_face: 6.0e32,
            mass: 6.0e32,
            r3_center: 0.0,
            l_center: 0.0,
            ln_r_center_hi: 0.0,
            ln_r_lo_own: 0.0,
            ln_r_lo_in: 0.0,
            inner_work: 0.0,
            e_start: 1.0e15,
            rho_start: 1.0,
            p_start: None,
            total: None,
            eps_grav_start: None,
            vel: None,
            dt: 1.0,
            l_scale: 1.0e38,
            eps_mdot: 0.0,
            mix_heat: 0.0,
            conv: crate::mlt::Convection {
                alpha: 2.0,
                criterion: crate::mlt::Criterion::Schwarzschild,
                schwarzschild_small_d_limit: None,
                henyey_y: crate::mlt::HENYEY_Y,
                henyey_nu: crate::mlt::HENYEY_NU,
                option: crate::mlt::MltOption::Henyey,
                zeta_form: crate::mlt::ZetaForm::Identity,
            },
            glc: 0.0,
            eps_diffusion: 0.0,
            cgrav: G,
            irradiation_heat: 0.0,
            entropy_heat: 0.0,
            extra_heat_held: 0.0,
            relax_extra_heat: 0.0,
            kap_start_surface: 1.0,
            surface_half_cell: false,
            momentum_outer_bc: false,
            surface: Surface::ConstantPt {
                ln_p: 0.0,
                ln_t: 0.0,
            },
            atm: super::super::ZoneAtm {
                point: None,
                table: None,
            },
            tdc: None,
            sticky: false,
            masked: None,
            fp: None,
            fp_dlnr: 0.0,
            gradr_factor: 1.0,
            gradr_dlnr: 0.0,
            ln_r_ref: 0.0,
            w_div_wc_bad: false,
            starspots: None,
            starspot_face: None,
            phot: 1.0,
            excess: None,
            gradt_fraction: None,
            mlt_pturb_factor: 0.0,
            mlt_vc_old: 0.0,
            mlt_vc_old_in: 0.0,
            include_mlt_pturb_in_thermo: false,
            gamma1_face: 1.0,
        };
        let p = |v: f64| Plain::<spyres_next_num::Exact>::new(v);
        let mk_cell = |lt: f64, lum: f64| UCell {
            c: Cell {
                ln_rho: p(0.0),
                ln_t: p(lt),
                ln_p: p(14.0 * LN10),
                e: p(1.0e15),
                grad_ad: p(0.4),
                cp: p(1.0e8),
                chi_rho: p(1.0),
                chi_t: p(1.0),
                kap: p(1.0),
                eps: p(0.0),
                ln_r: p((3.0e10_f64).ln()),
                lum: p(lum),
            },
            u: p(0.0),
            gamma1: p(1.4),
        };
        let mut uz = UZone {
            dm_in: 2.0e32,
            g_m: G * 6.0e32,
            g_m_in: G * 4.0e32,
            m_in: 4.0e32,
            u_start: 0.0,
            cs_start: 1.0e7,
            r_start: 3.0e10,
            r_start_in: 2.0e10,
            dln: None,
            force_zero: false,
            scal: 1.0,
            ln_rho_start: (0.0, 0.0),
            fixed_vsurf: None,
            momentum_outer_bc: false,
            rot_fp_in: None,
            rot_fp_dlnr_in: 0.0,
            rot_ln_r_ref_in: 0.0,
            w_div_wc_in_bad: false,
            convective: s.u_conv[2],
            log_t: 7.0,
            rti_sig_out: 0.0,
            rti_sig_in: 0.0,
            rti_e_sig_out: 0.0,
            rti_e_sig_in: 0.0,
            rti_kick_out: 0.0,
            rti_kick_in: 0.0,
            other_kap_override: None,
        };
        let got = u_zone_rows(
            &z,
            &uz,
            &super::super::RIEMANN_DEFAULT,
            Some(mk_cell(15.9, 1.0e38)),
            mk_cell(16.0, 1.0e38),
            Some(mk_cell(16.1, 1.0e38)),
            &spyres_next_engine::extras::NoExtras,
        )
        .expect("u_zone_rows radiative");
        let want_rad = dprad_dm_row(
            DpradFace {
                l_rad: p(1.0e38),
                r: p((3.0e10_f64).ln().exp()),
                kap: p(1.0),
                kap_out: p(1.0),
                t: p((16.0_f64).exp()),
                t_out: p((15.9_f64).exp()),
            },
            (z.dm_out, z.dm),
            0.5,
            z.e_start * z.rho_start,
            super::super::RIEMANN_DEFAULT.min_kap_for_dprad,
        );
        assert!(
            (got[1].val() - want_rad.val()).abs() <= 1e-14,
            "expected L_rad == L: got={} want={}",
            got[1].val(),
            want_rad.val()
        );
        // Contrast: keeping the singleton convective changes the temperature row.
        uz.convective = true;
        let conv_row = u_zone_rows(
            &z,
            &uz,
            &super::super::RIEMANN_DEFAULT,
            Some(mk_cell(15.9, 1.0e38)),
            mk_cell(16.0, 1.0e38),
            Some(mk_cell(16.1, 1.0e38)),
            &spyres_next_engine::extras::NoExtras,
        )
        .expect("u_zone_rows convective");
        assert!(
            (conv_row[1].val() - want_rad.val()).abs() > 1e-6,
            "expected convective face to differ from radiative L_rad == L"
        );
    }

    #[test]
    fn prepare_u_refuses_missing_or_wrong_length_mix_classes() {
        use std::sync::{Arc, Mutex};

        let (mut s, start) = make_test_u_structure(4);
        // None slot -> loud error (no fallback).
        let err_none = s
            .prepare_u::<spyres_next_num::Exact>(&start)
            .expect_err("missing slot must fail");
        assert!(err_none.to_string().contains("not wired"));

        // Wrong length -> loud error (no fallback).
        s.u_mix_classes = Some(Arc::new(Mutex::new(vec![MixClass::None; 2])));
        let err_len = s
            .prepare_u::<spyres_next_num::Exact>(&start)
            .expect_err("wrong length must fail");
        assert!(err_len.to_string().contains("wrong length"));
    }
}
