// SPDX-License-Identifier: GPL-3.0-or-later
//! Steady-state equilibrium links and beta-decay rate caps for `approx21`
//! (`approx21_special_reactions` in `net/private/net_approx21.f90` lines 352–923).

use std::fmt::Write as _;

use spyres_autodiff::f_min_mesa;
use spyres_utils::is_bad;

use crate::approx21::Approx21Indices;
use crate::approx21_dydt::reaction_name_at;
use crate::derivs_support::fl_epsnuc_3alf_with_derivs;
use crate::types::{
    NetError, APPROX21_CO56_NUM_MESA_REACTIONS, APPROX21_NUM_MESA_REACTIONS,
};

pub(crate) use crate::approx21_qs::{
    get_qs_rfe56ec, try_get_qs_rfe56ec_with_tables,
};
pub use crate::approx21_qs::{
    global_approx21_qs, std_reaction_qs_tables, try_global_approx21_qs,
    Approx21ReactionQs,
};

/// Evaluates `approx21_special_reactions` (`net/private/net_approx21.f90` lines 352–923).
///
/// # Errors
///
/// Returns [`NetError::IntegrationError`] where upstream stops the run: when
/// any `ratdum(i) < 0` for `i <= num_mesa_reactions` (`mesa_error`,
/// `net_approx21.f90:393-402`), or when `dratdumdy1(iralf2)` is `NaN` or
/// infinite (`stop`, `net_approx21.f90:835-849`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn approx21_special_reactions(
    idx: &Approx21Indices,
    btemp: f64,
    bden: f64,
    abar: f64,
    zbar: f64,
    y: &[f64],
    use_3a_fl: bool,
    conv_eps_3a: f64,
    ratdum: &mut [f64],
    dratdumdt: &mut [f64],
    dratdumdd: &mut [f64],
    dratdumdy1: &mut [f64],
    dratdumdy2: &mut [f64],
) -> Result<(), NetError> {
    const TINY_DENOM: f64 = 1.0e-50;
    const TINY_Y: f64 = 1.0e-30;

    if use_3a_fl {
        if y[idx.ihe4] < TINY_Y {
            ratdum[idx.ir3a] = 0.0;
            dratdumdt[idx.ir3a] = 0.0;
            dratdumdd[idx.ir3a] = 0.0;
        } else {
            let (fl_eps, dfl_dt, dfl_drho) = fl_epsnuc_3alf_with_derivs(
                btemp,
                bden,
                4.0 * y[idx.ihe4],
                abar / zbar,
            );
            let xx =
                conv_eps_3a * y[idx.ihe4] * y[idx.ihe4] * y[idx.ihe4] / 6.0;
            ratdum[idx.ir3a] = fl_eps / xx;
            dratdumdt[idx.ir3a] = dfl_dt / xx;
            dratdumdd[idx.ir3a] = dfl_drho / xx;
        }
    }

    // `net/private/net_approx21.f90:393-402`: a negative rate is a missing
    // rate, and upstream stops with `mesa_error` after listing every one.
    let num_mesa_reactions = if idx.plus_co56 {
        APPROX21_CO56_NUM_MESA_REACTIONS
    } else {
        APPROX21_NUM_MESA_REACTIONS
    };
    let mut missing = String::new();
    for (i, &r) in ratdum.iter().enumerate().take(num_mesa_reactions) {
        if r < 0.0 {
            let _ = write!(
                missing,
                "\napprox21 missing rate for {} {} {r} {btemp} {} {bden} {}",
                reaction_name_at(idx, i),
                i + 1,
                spyres_math::log10(btemp),
                spyres_math::log10(bden),
            );
        }
    }
    if !missing.is_empty() {
        return Err(NetError::IntegrationError(format!(
            "approx21_special_reactions: negative rate{missing}"
        )));
    }

    let set_eq_link_2 = |ir: usize,
                         r1: usize,
                         r2: usize,
                         zz: f64,
                         d_dy: f64,
                         denomdt: f64,
                         denomdd: f64,
                         ratdum: &mut [f64],
                         dratdumdt: &mut [f64],
                         dratdumdd: &mut [f64],
                         dratdumdy1: &mut [f64]| {
        ratdum[ir] = ratdum[r1] * ratdum[r2] * zz;
        dratdumdy1[ir] = ratdum[ir] * zz * d_dy;
        dratdumdt[ir] = dratdumdt[r1] * ratdum[r2] * zz
            + ratdum[r1] * dratdumdt[r2] * zz
            - ratdum[ir] * zz * denomdt;
        dratdumdd[ir] = dratdumdd[r1] * ratdum[r2] * zz
            + ratdum[r1] * dratdumdd[r2] * zz
            - ratdum[ir] * zz * denomdd;
    };

    for &ir in &[
        idx.ir1f54,
        idx.ir2f54,
        idx.irfe56_aux1,
        idx.irfe56_aux2,
        idx.irfe56_aux3,
        idx.irfe56_aux4,
        idx.ir3f54,
        idx.ir4f54,
        idx.ir5f54,
        idx.ir6f54,
        idx.ir7f54,
        idx.ir8f54,
    ] {
        ratdum[ir] = 0.0;
        dratdumdy1[ir] = 0.0;
        dratdumdt[ir] = 0.0;
        dratdumdd[ir] = 0.0;
    }

    // fe52(n,g)fe53(n,g)fe54 equilibrium links
    let denom = ratdum[idx.ir53gn] + y[idx.ineut] * ratdum[idx.ir53ng];
    if denom > TINY_DENOM && btemp > 1.5e9 {
        let denomdt =
            dratdumdt[idx.ir53gn] + y[idx.ineut] * dratdumdt[idx.ir53ng];
        let denomdd =
            dratdumdd[idx.ir53gn] + y[idx.ineut] * dratdumdd[idx.ir53ng];
        let zz = 1.0 / denom;
        let d_dy = -ratdum[idx.ir53ng];
        set_eq_link_2(
            idx.ir1f54, idx.ir54gn, idx.ir53gn, zz, d_dy, denomdt, denomdd,
            ratdum, dratdumdt, dratdumdd, dratdumdy1,
        );
        set_eq_link_2(
            idx.ir2f54, idx.ir52ng, idx.ir53ng, zz, d_dy, denomdt, denomdd,
            ratdum, dratdumdt, dratdumdd, dratdumdy1,
        );
    }

    // fe54(n,g)fe55(n,g)fe56 equilibrium links
    let denom = ratdum[idx.ir55gn] + y[idx.ineut] * ratdum[idx.ir55ng];
    if denom > TINY_DENOM && btemp > 1.5e9 {
        let denomdt =
            dratdumdt[idx.ir55gn] + y[idx.ineut] * dratdumdt[idx.ir55ng];
        let denomdd =
            dratdumdd[idx.ir55gn] + y[idx.ineut] * dratdumdd[idx.ir55ng];
        let zz = 1.0 / denom;
        let d_dy = -ratdum[idx.ir55ng];
        set_eq_link_2(
            idx.irfe56_aux1,
            idx.ir56gn,
            idx.ir55gn,
            zz,
            d_dy,
            denomdt,
            denomdd,
            ratdum,
            dratdumdt,
            dratdumdd,
            dratdumdy1,
        );
        set_eq_link_2(
            idx.irfe56_aux2,
            idx.ir54ng,
            idx.ir55ng,
            zz,
            d_dy,
            denomdt,
            denomdd,
            ratdum,
            dratdumdt,
            dratdumdd,
            dratdumdy1,
        );
    }

    // fe54(a,p)co57(g,p)fe56 equilibrium links
    let denom = ratdum[idx.irco57gp] + y[idx.iprot] * ratdum[idx.irco57pa];
    if denom > TINY_DENOM && btemp > 1.5e9 {
        let denomdt =
            dratdumdt[idx.irco57gp] + y[idx.iprot] * dratdumdt[idx.irco57pa];
        let denomdd =
            dratdumdd[idx.irco57gp] + y[idx.iprot] * dratdumdd[idx.irco57pa];
        let zz = 1.0 / denom;
        let d_dy = -ratdum[idx.irco57pa];
        set_eq_link_2(
            idx.irfe56_aux3,
            idx.irfe56pg,
            idx.irco57pa,
            zz,
            d_dy,
            denomdt,
            denomdd,
            ratdum,
            dratdumdt,
            dratdumdd,
            dratdumdy1,
        );
        set_eq_link_2(
            idx.irfe56_aux4,
            idx.irfe54ap,
            idx.irco57gp,
            zz,
            d_dy,
            denomdt,
            denomdd,
            ratdum,
            dratdumdt,
            dratdumdd,
            dratdumdy1,
        );
    }

    // co55 equilibrium links r3f54..r8f54
    let denom = ratdum[idx.ircogp]
        + y[idx.iprot] * (ratdum[idx.ircopg] + ratdum[idx.ircopa]);
    if denom > TINY_DENOM && btemp > 1.5e9 {
        let denomdt = dratdumdt[idx.ircogp]
            + y[idx.iprot] * (dratdumdt[idx.ircopg] + dratdumdt[idx.ircopa]);
        let denomdd = dratdumdd[idx.ircogp]
            + y[idx.iprot] * (dratdumdd[idx.ircopg] + dratdumdd[idx.ircopa]);
        let zz = 1.0 / denom;
        let d_dp = -(ratdum[idx.ircopg] + ratdum[idx.ircopa]);

        for (ir, r1, r2) in [
            (idx.ir3f54, idx.irfepg, idx.ircopg),
            (idx.ir4f54, idx.irnigp, idx.ircogp),
            (idx.ir5f54, idx.irfepg, idx.ircopa),
            (idx.ir6f54, idx.irfeap, idx.ircogp),
            (idx.ir7f54, idx.irfeap, idx.ircopg),
            (idx.ir8f54, idx.irnigp, idx.ircopa),
        ] {
            set_eq_link_2(
                ir, r1, r2, zz, d_dp, denomdt, denomdd, ratdum, dratdumdt,
                dratdumdd, dratdumdy1,
            );
        }
    }

    // Photodisintegrated n and p back to he4 equilibrium links
    for &ir in &[idx.iralf1, idx.iralf2] {
        ratdum[ir] = 0.0;
        dratdumdy1[ir] = 0.0;
        dratdumdy2[ir] = 0.0;
        dratdumdt[ir] = 0.0;
        dratdumdd[ir] = 0.0;
    }

    let denom = ratdum[idx.irhegp] * ratdum[idx.irdgn]
        + y[idx.ineut] * ratdum[idx.irheng] * ratdum[idx.irdgn]
        + y[idx.ineut] * y[idx.iprot] * ratdum[idx.irheng] * ratdum[idx.irdpg];
    if denom > TINY_DENOM && btemp > 1.5e9 {
        let denomdt = dratdumdt[idx.irhegp] * ratdum[idx.irdgn]
            + ratdum[idx.irhegp] * dratdumdt[idx.irdgn]
            + y[idx.ineut]
                * (dratdumdt[idx.irheng] * ratdum[idx.irdgn]
                    + ratdum[idx.irheng] * dratdumdt[idx.irdgn])
            + y[idx.ineut]
                * y[idx.iprot]
                * (dratdumdt[idx.irheng] * ratdum[idx.irdpg]
                    + ratdum[idx.irheng] * dratdumdt[idx.irdpg]);
        let denomdd = dratdumdd[idx.irhegp] * ratdum[idx.irdgn]
            + ratdum[idx.irhegp] * dratdumdd[idx.irdgn]
            + y[idx.ineut]
                * (dratdumdd[idx.irheng] * ratdum[idx.irdgn]
                    + ratdum[idx.irheng] * dratdumdd[idx.irdgn])
            + y[idx.ineut]
                * y[idx.iprot]
                * (dratdumdd[idx.irheng] * ratdum[idx.irdpg]
                    + ratdum[idx.irheng] * dratdumdd[idx.irdpg]);
        let zz = 1.0 / denom;

        ratdum[idx.iralf1] =
            ratdum[idx.irhegn] * ratdum[idx.irhegp] * ratdum[idx.irdgn] * zz;
        dratdumdy1[idx.iralf1] = -ratdum[idx.iralf1]
            * zz
            * (ratdum[idx.irheng] * ratdum[idx.irdgn]
                + y[idx.iprot] * ratdum[idx.irheng] * ratdum[idx.irdpg]);
        dratdumdy2[idx.iralf1] = -ratdum[idx.iralf1]
            * zz
            * y[idx.ineut]
            * ratdum[idx.irheng]
            * ratdum[idx.irdpg];
        dratdumdt[idx.iralf1] =
            dratdumdt[idx.irhegn] * ratdum[idx.irhegp] * ratdum[idx.irdgn] * zz
                + ratdum[idx.irhegn]
                    * dratdumdt[idx.irhegp]
                    * ratdum[idx.irdgn]
                    * zz
                + ratdum[idx.irhegn]
                    * ratdum[idx.irhegp]
                    * dratdumdt[idx.irdgn]
                    * zz
                - ratdum[idx.iralf1] * zz * denomdt;
        dratdumdd[idx.iralf1] =
            dratdumdd[idx.irhegn] * ratdum[idx.irhegp] * ratdum[idx.irdgn] * zz
                + ratdum[idx.irhegn]
                    * dratdumdd[idx.irhegp]
                    * ratdum[idx.irdgn]
                    * zz
                + ratdum[idx.irhegn]
                    * ratdum[idx.irhegp]
                    * dratdumdd[idx.irdgn]
                    * zz
                - ratdum[idx.iralf1] * zz * denomdd;

        ratdum[idx.iralf2] =
            ratdum[idx.irheng] * ratdum[idx.irdpg] * ratdum[idx.irhng] * zz;
        dratdumdy1[idx.iralf2] = -ratdum[idx.iralf2]
            * zz
            * (ratdum[idx.irheng] * ratdum[idx.irdgn]
                + y[idx.iprot] * ratdum[idx.irheng] * ratdum[idx.irdpg]);
        // `net/private/net_approx21.f90:835-849`: upstream prints the terms
        // of `denom` and stops.
        if is_bad(dratdumdy1[idx.iralf2]) {
            return Err(NetError::IntegrationError(format!(
                "approx21_special_reactions: bad dratdumdy1(iralf2) = {} \
                 (denom = {denom}, zz = {zz}, y(ineut) = {}, y(iprot) = {})",
                dratdumdy1[idx.iralf2], y[idx.ineut], y[idx.iprot],
            )));
        }
        dratdumdy2[idx.iralf2] = -ratdum[idx.iralf2]
            * zz
            * y[idx.ineut]
            * ratdum[idx.irheng]
            * ratdum[idx.irdpg];
        dratdumdt[idx.iralf2] =
            dratdumdt[idx.irheng] * ratdum[idx.irdpg] * ratdum[idx.irhng] * zz
                + ratdum[idx.irheng]
                    * dratdumdt[idx.irdpg]
                    * ratdum[idx.irhng]
                    * zz
                + ratdum[idx.irheng]
                    * ratdum[idx.irdpg]
                    * dratdumdt[idx.irhng]
                    * zz
                - ratdum[idx.iralf2] * zz * denomdt;
        dratdumdd[idx.iralf2] =
            dratdumdd[idx.irheng] * ratdum[idx.irdpg] * ratdum[idx.irhng] * zz
                + ratdum[idx.irheng]
                    * dratdumdd[idx.irdpg]
                    * ratdum[idx.irhng]
                    * zz
                + ratdum[idx.irheng]
                    * ratdum[idx.irdpg]
                    * dratdumdd[idx.irhng]
                    * zz
                - ratdum[idx.iralf2] * zz * denomdd;
    }

    // Beta limits (`net/private/net_approx21.f90:874,889,899`,
    // `net_approx21.o:10868,10914,10999`: `minsd %xmm0(=xx), %xmm3(=ratdum(ir))`
    // returns `xx` if `ratdum(ir)` is NaN and skips `dratdumdy1 = -xx / y_iso`).
    let mut apply_beta_cap = |ir: usize, y_iso: f64, xx: f64| {
        ratdum[ir] = f_min_mesa(ratdum[ir], xx);
        if ratdum[ir] == xx {
            dratdumdy1[ir] = -xx / y_iso;
            dratdumdt[ir] = 0.0;
            dratdumdd[ir] = 0.0;
        } else {
            dratdumdy1[ir] = 0.0;
        }
    };
    if y[idx.ihe4] > TINY_Y {
        apply_beta_cap(idx.irhe3ag, y[idx.ihe4], 0.896 / y[idx.ihe4]);
    }
    if y[idx.ih1] > TINY_Y {
        apply_beta_cap(idx.irnpg, y[idx.ih1], 5.68e-3 / (y[idx.ih1] * 1.57));
        apply_beta_cap(idx.iropg, y[idx.ih1], 0.0105 / y[idx.ih1]);
    }
    Ok(())
}
