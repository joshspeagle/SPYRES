// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `eps_diffusion` (`star/private/element_diffusion.f90:577`, with
//! `energy_start` set right before the call, `:76-80`) as the transport
//! forms it ([`eps_diffusion`]), against the frozen EOS on MESA's own
//! diffusion call (the frozen `do_solve_diffusion`) over captured steps of
//! `1.5M_with_diffusion` (`#2225`).
#![allow(clippy::float_cmp)]

#[path = "support/diffusion_captures.rs"]
mod support;

use spyres_eos::{EosConfig, I_FRAC_SKYE, I_LN_E};
use spyres_next_engine::micro::ThermoBatch;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_eos::oracle::frozen_zones;
use spyres_next_eos::skye::linear_ion_offset_from_za;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::element_diffusion::transport::eps_diffusion;
use support::{captures, case, eos, NAMES};

/// `(nz, 8)` cell-major mass fractions as species-major.
fn species_major(xa: &[f64], nz: usize) -> SpeciesMajor {
    let mut x = SpeciesMajor::zeros(8, nz);
    for k in 0..nz {
        for j in 0..8 {
            x.set(j, k, xa[k * 8 + j]);
        }
    }
    x
}

#[test]
fn eps_diffusion_matches_the_frozen_eos_on_mesas_own_diffusion_call_cell_by_cell(
) {
    let Some(root) = captures("eps_diffusion") else {
        return;
    };
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let ids: Vec<usize> = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let props =
        spyres_chem::SpeciesProps::from_catalog(cat, &ids).expect("props");
    let mut cfg_no_off = EosConfig::default();
    cfg_no_off.skye.skye_use_ion_offsets = false;
    for (window, model) in [
        ("p1_start", 1),
        ("p1_start", 2),
        ("p1_mid-ms", 250),
        ("p1_mid-ms", 290),
        ("p1_late", 425),
    ] {
        let c = case(&root, window, model);
        let s = &c.s;
        let nz = s.nz;
        let before = species_major(&s.xa, nz);
        let after = species_major(&c.mesa.xa_after, nz);
        // The frozen EOS at each cell's density and temperature, before
        // (cells 0..nz) and after (nz..2 nz) the call.
        let mut x = SpeciesMajor::zeros(8, 2 * nz);
        for k in 0..nz {
            for j in 0..8 {
                x.set(j, k, before.get(j, k));
                x.set(j, nz + k, after.get(j, k));
            }
        }
        let batch = ThermoBatch {
            first_zone: 0,
            ln_rho: [s.ln_rho.as_slice(), s.ln_rho.as_slice()].concat(),
            ln_t: [s.ln_t.as_slice(), s.ln_t.as_slice()].concat(),
            abar: vec![1.0; 2 * nz],
            zbar: vec![1.0; 2 * nz],
            x,
            eta: Vec::new(),
        };
        // Evaluate frozen EOS without its normalized Skye ion offset
        // (`ion_offset.f90:58-81`), then add `#192`'s mass-additive linear
        // offset matching `support::eos()` (`ion_offsets = true`).
        let fz = frozen_zones(&ids, &cfg_no_off, &batch);
        let energy_at = |idx: usize, xa_src: &SpeciesMajor, k: usize| {
            let z = &fz[idx];
            let e0 = Exact::exp(z.res[I_LN_E]);
            let w = z.res[I_FRAC_SKYE];
            if w > 0.0 {
                let xa_k: Vec<f64> = (0..8).map(|j| xa_src.get(j, k)).collect();
                let off =
                    linear_ion_offset_from_za(&xa_k, &props.z_int, &props.a);
                e0 + w * off
            } else {
                e0
            }
        };
        let state = State {
            dm: s.dm.clone(),
            ln_rho: s.ln_rho.clone(),
            ln_t: s.ln_t.clone(),
            x: after,
            ..State::default()
        };
        let ours = eps_diffusion(eos(), &state, &before, 8, s.dt)
            .unwrap_or_else(|e| panic!("{window} {model}: {e}"));
        let (mut worst, mut changed, mut big) = (0.0_f64, 0, 0.0_f64);
        let mut heat = 0.0;
        for k in 0..nz {
            let (eb, ea) =
                (energy_at(k, &before, k), energy_at(nz + k, &state.x, k));
            let frozen = (eb - ea) / s.dt;
            let same = (0..8).all(|j| {
                before.get(j, k).to_bits() == state.x.get(j, k).to_bits()
            });
            if same {
                assert_eq!(ours[k], 0.0, "{window} {model} cell {k}");
                assert_eq!(frozen, 0.0, "{window} {model} cell {k}");
                continue;
            }
            changed += 1;
            // Each energy agrees with the frozen EOS to 1e-12 relative
            // (`spyres-next-eos/tests/against_frozen.rs`), so the
            // difference to 1e-12 (|e_before| + |e_after|) / dt.
            let bound = 1e-12 * (eb.abs() + ea.abs()) / s.dt;
            let d = (ours[k] - frozen).abs() / bound;
            assert!(
                d <= 1.0,
                "{window} {model} cell {k}: ours {:e} frozen {frozen:e} \
                 ({d:.2} of the bound)",
                ours[k]
            );
            worst = worst.max(d);
            big = big.max(frozen.abs());
            heat += s.dm[k] * frozen;
        }
        assert!(changed > 0, "{window} {model}: diffusion changed nothing");
        println!(
            "{window} model {model}: {changed} of {nz} cells changed, worst \
             {worst:.3} of the EOS bound, largest |eps_diffusion| {big:.3e} \
             erg/g/s, sum dm eps {heat:.3e} erg/s"
        );
    }
}
