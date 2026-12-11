// SPDX-License-Identifier: GPL-3.0-or-later
//! `eval_weak_reaction_info` over arrays of reactions
//! (`rates/public/rates_lib.f90:729-768`, `rates/private/eval_weak.f90:32-321`)
//! against MESA `26.4.1`, bit for bit: the weaklib evaluation, the Suzuki
//! replacement, the low-temperature blend with `weak_lowT_rate`, and the
//! special weak rates (`do_ecapture`). Reference:
//! `benchmarks/fortran_mesa/weak_info_oracles/mesa_26_4_1_weak_info_oracles.tsv`.

use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_rates::coulomb::coulomb_set_context;
use spyres_rates::ecapture::SpecialWeakRates;
use spyres_rates::loader::{EcaptureTables, RatesCatalog};
use spyres_rates::types::{CoulombMuiOption, CoulombVsOption, WeakRateEval};
use spyres_rates::user_tables::ActiveWeakTables;
use spyres_rates::weak::{
    eval_weak_reaction_info_n, WeakInfoState, WeaklibBlendControls,
};

const TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/weak_info_oracles/mesa_26_4_1_weak_info_oracles.tsv"
);

/// The generator's starting value for every output, so entries the routine
/// leaves untouched are visible.
const SENTINEL: f64 = 7.0;

fn hex(s: &str) -> f64 {
    f64::from_bits(
        u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex"),
    )
}

fn fields(e: &WeakRateEval) -> [f64; 9] {
    [
        e.lambda,
        e.dlambda_dln_t,
        e.dlambda_dln_rho,
        e.q,
        e.dq_dln_t,
        e.dq_dln_rho,
        e.qneu,
        e.dqneu_dln_t,
        e.dqneu_dln_rho,
    ]
}

/// Reaction ids and weak table ids from the generator's
/// `reaction:lhs:rhs:ids` entries, checking each table's pair.
fn parse_entries(
    spec: &str,
    catalog: &RatesCatalog,
    active: &ActiveWeakTables,
) -> (Vec<i32>, Vec<usize>) {
    let mut ids = Vec::new();
    let mut rids = Vec::new();
    if spec == "-" {
        return (ids, rids);
    }
    for e in spec.split(',') {
        let p: Vec<&str> = e.split(':').collect();
        rids.push(if p[0] == "-" {
            0
        } else {
            catalog.reaction_id_by_name(p[0]).expect("reaction")
        });
        let wid: i32 = p[3].parse().expect("wid");
        if let Ok(w) = usize::try_from(wid) {
            if w > 0 {
                let t = &active.tables()[w - 1];
                assert_eq!(
                    (t.lhs_name.as_str(), t.rhs_name.as_str()),
                    (p[1], p[2])
                );
            }
        }
        ids.push(wid);
    }
    (ids, rids)
}

#[test]
fn eval_weak_reaction_info_arrays_match_mesa_26_4_1_bit_for_bit() {
    let catalog = RatesCatalog::builtin();
    let active = ActiveWeakTables::default_builtin();
    let special = SpecialWeakRates {
        tables: EcaptureTables::builtin().clone(),
        which_mui: CoulombMuiOption::None,
        which_vs: CoulombVsOption::None,
    };
    let blend = WeaklibBlendControls::default();
    let sentinel = WeakRateEval {
        lambda: SENTINEL,
        dlambda_dln_t: SENTINEL,
        dlambda_dln_rho: SENTINEL,
        q: SENTINEL,
        dq_dln_t: SENTINEL,
        dq_dln_rho: SENTINEL,
        qneu: SENTINEL,
        dqneu_dln_t: SENTINEL,
        dqneu_dln_rho: SENTINEL,
    };
    let mut rows = 0;
    with_numerics_mode(NumericsMode::Strict, || {
        for line in TSV.lines().filter(|l| !l.starts_with('#')) {
            let c: Vec<&str> = line.split('\t').collect();
            assert_eq!(c.len(), 11, "row {line}");
            let label = c[0];
            let state = WeakInfoState {
                t9: hex(c[1]),
                ye_rho: hex(c[2]),
                eta: hex(c[3]),
                d_eta_dln_t: hex(c[4]),
                d_eta_dln_rho: hex(c[5]),
            };
            let use_suzuki = c[6] == "T";
            let do_ecapture = c[7] == "T";
            let (ids, rids) = parse_entries(c[8], catalog, &active);
            let ierr: i32 = c[9].parse().expect("ierr");
            let want: Vec<f64> = if c[10] == "-" {
                Vec::new()
            } else {
                c[10].split(',').map(hex).collect()
            };
            assert_eq!(want.len(), 9 * ids.len(), "{label}");

            let temp = state.t9 * 1e9;
            let rho = state.ye_rho / 0.5;
            let cc = coulomb_set_context(
                temp,
                rho,
                spyres_math::log10(temp),
                spyres_math::log10(rho),
                10.0,
                20.0,
                110.0,
            );
            let mut out = vec![sentinel; ids.len()];
            let got = eval_weak_reaction_info_n(
                &active,
                catalog,
                &ids,
                &rids,
                do_ecapture.then_some((&special, &cc)),
                &state,
                use_suzuki,
                &blend,
                &mut out,
            );
            assert_eq!(
                got.is_err(),
                ierr != 0,
                "{label}: ierr {ierr}, got {got:?}"
            );
            for (i, o) in out.iter().enumerate() {
                for (k, g) in fields(o).iter().enumerate() {
                    let w = want[9 * i + k];
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{label} entry {} field {k}: got {g:e}, want {w:e}",
                        i + 1
                    );
                }
            }
            rows += 1;
        }
    });
    assert_eq!(rows, 60);
}
