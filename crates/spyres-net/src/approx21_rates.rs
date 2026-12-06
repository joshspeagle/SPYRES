// SPDX-License-Identifier: GPL-3.0-or-later
//! Weak reaction rate evaluation and $(p,\alpha)/(p,\gamma)$ branching
//! fractions for `approx21` (`net/private/net_approx21.f90` lines 225–348).

use spyres_chem::NuclideCatalog;
use spyres_rates::{eval_ecapnuc_rate, WeakRateEval};

use crate::approx21::Approx21Indices;
use crate::derivs_support::eval_weak_blended_no_special;

/// Evaluates `(p,a)/(p,g)` branching fractions in `ratraw`, `dratrawdt`, and
/// `dratrawdd` (`approx21_pa_pg_fractions` in `net/private/net_approx21.f90`
/// lines 225–280).
pub fn approx21_pa_pg_fractions(
    idx: &Approx21Indices,
    ratraw: &mut [f64],
    dratrawdt: &mut [f64],
    dratrawdd: &mut [f64],
) {
    // `net/private/net_approx21.f90:233-237`: `ifg` is set after `set1`, so on
    // the `tot <= 1d-30` branch `dratrawdt(ifg) = -dratrawdt(ifa)` is `-0.0`.
    set1(
        ratraw,
        dratrawdt,
        dratrawdd,
        idx.ifa,
        idx.irn15pg,
        idx.irn15pa,
    );
    ratraw[idx.ifg] = 1.0 - ratraw[idx.ifa];
    dratrawdt[idx.ifg] = -dratrawdt[idx.ifa];
    dratrawdd[idx.ifg] = -dratrawdd[idx.ifa];

    // `net/private/net_approx21.f90:239-245`
    for (ifa, irpg, irpa) in [
        (idx.irr1, idx.iralpg, idx.iralpa),
        (idx.irs1, idx.irppg, idx.irppa),
        (idx.irt1, idx.irclpg, idx.irclpa),
        (idx.iru1, idx.irkpg, idx.irkpa),
        (idx.irv1, idx.irscpg, idx.irscpa),
        (idx.irw1, idx.irvpg, idx.irvpa),
        (idx.irx1, idx.irmnpg, idx.irmnpa),
    ] {
        set1(ratraw, dratrawdt, dratrawdd, ifa, irpg, irpa);
    }
}

/// Contained `set1` of `approx21_pa_pg_fractions`
/// (`net/private/net_approx21.f90:250-278`): the `(p,a)` fraction of the
/// `(p,g) + (p,a)` total and its `T` and `Rho` derivatives.
fn set1(
    ratraw: &mut [f64],
    dratrawdt: &mut [f64],
    dratrawdd: &mut [f64],
    ifa: usize,
    irpg: usize,
    irpa: usize,
) {
    let ff1 = ratraw[irpg];
    let dff1dt = dratrawdt[irpg];
    let dff1dd = dratrawdd[irpg];
    let ff2 = ratraw[irpa];
    let dff2dt = dratrawdt[irpa];
    let dff2dd = dratrawdd[irpa];
    let tot = ff1 + ff2;
    let dtotdt = dff1dt + dff2dt;
    let dtotdd = dff1dd + dff2dd;
    if tot > 1.0e-30 {
        let invtot = 1.0 / tot;
        ratraw[ifa] = ff2 * invtot;
        dratrawdt[ifa] = dff2dt * invtot - ff2 * invtot * invtot * dtotdt;
        dratrawdd[ifa] = dff2dd * invtot - ff2 * invtot * invtot * dtotdd;
    } else {
        ratraw[ifa] = 0.0;
        dratrawdt[ifa] = 0.0;
        dratrawdd[ifa] = 0.0;
    }
}

/// Evaluates `approx21_weak_rates` (`net/private/net_approx21.f90` lines 284–348).
#[allow(clippy::too_many_arguments)]
pub fn approx21_weak_rates<'a>(
    idx: &Approx21Indices,
    ratraw: &mut [f64],
    dratrawdt: &mut [f64],
    dratrawdd: &mut [f64],
    temp: f64,
    den: f64,
    ye: f64,
    eta: f64,
    weak_rate_factor: f64,
    special_weak: Option<&spyres_rates::SpecialWeakRates>,
    user_weak_table: impl Fn([u16; 2]) -> Option<&'a spyres_rates::WeakTable>,
) -> Result<(), crate::types::NetError> {
    let (rpen, rnep, _, _) = eval_ecapnuc_rate(eta, temp, den);
    ratraw[idx.irpen] = rpen;
    dratrawdt[idx.irpen] = 0.0;
    dratrawdd[idx.irpen] = 0.0;
    ratraw[idx.irnep] = rnep;
    dratrawdt[idx.irnep] = 0.0;
    dratrawdd[idx.irnep] = 0.0;

    let t9 = temp * 1.0e-9;
    let ye_rho = ye * den;
    let cat = NuclideCatalog::builtin_ref();
    let cid_ni56 = cat.get_nuclide_index("ni56").unwrap_or(0) as u16;
    let cid_co56 = cat.get_nuclide_index("co56").unwrap_or(0) as u16;
    let cid_fe56 = cat.get_nuclide_index("fe56").unwrap_or(0) as u16;

    let ni_rxn = if idx.plus_co56 {
        "rni56ec_to_co56"
    } else {
        "rni56ec_to_fe56"
    };
    // Upstream `eval1_weak_rate` (`net/private/net_derivs.f90:1582-1667`)
    // calls `eval_weak_reaction_info` (`rates_lib.f90:729-767`): the weaklib
    // value, then, with `do_ecapture`, the ecapture override, with
    // `d_eta_dlnT = d_eta_dlnRho = 0` (`net_derivs.f90:1636-1637`) and a
    // `Coulomb_Info` it never fills (`:1597`, `:1641`). The override reads
    // that context only past its gate, for a listed pair, with a Coulomb
    // option other than `None`; that path is an error
    // (`SpecialWeakRates::eval_reaction_unset_coulomb`, `DECISIONS #43`,
    // deferred `#894`).
    let override_special = |ev: &mut WeakRateEval,
                            lhs: &str,
                            rhs: &str,
                            rxn: &str|
     -> Result<(), crate::types::NetError> {
        if let Some(sw) = special_weak {
            let ec = sw
                .eval_reaction_unset_coulomb(lhs, rhs, t9, eta, 0.0, 0.0)
                .map_err(|e| {
                    crate::types::NetError::IntegrationError(format!(
                        "special weak rate '{rxn}' ({lhs} -> {rhs}): {e}"
                    ))
                })?;
            if let Some(ec) = ec {
                *ev = ec;
            }
        }
        Ok(())
    };
    let mut ni_ev = eval_weak_blended_no_special(
        ni_rxn,
        [cid_ni56, cid_co56],
        true,
        user_weak_table([cid_ni56, cid_co56]),
        t9,
        ye_rho,
        false,
    )?;
    override_special(&mut ni_ev, "ni56", "co56", ni_rxn)?;
    ratraw[idx.irn56ec] = ni_ev.lambda * weak_rate_factor;
    dratrawdt[idx.irn56ec] = 0.0;
    dratrawdd[idx.irn56ec] = 0.0;

    if idx.plus_co56 {
        let mut co_ev = eval_weak_blended_no_special(
            "rco56ec_to_fe56",
            [cid_co56, cid_fe56],
            true,
            user_weak_table([cid_co56, cid_fe56]),
            t9,
            ye_rho,
            false,
        )?;
        override_special(&mut co_ev, "co56", "fe56", "rco56ec_to_fe56")?;
        ratraw[idx.irco56ec] = co_ev.lambda * weak_rate_factor;
        dratrawdt[idx.irco56ec] = 0.0;
        dratrawdd[idx.irco56ec] = 0.0;
    }
    Ok(())
}
