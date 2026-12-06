// SPDX-License-Identifier: GPL-3.0-or-later
//! REACLIB handle parsing and inverse-rate detailed-balance coefficients
//! (`rates/private/reaclib_support.f90`).

use spyres_chem::{NuclideCatalog, NuclideEntry};
use spyres_const::{BOLTZM, MEV_TO_ERGS};

use crate::tfactors::compute_rev_ratio_c1_with_fac;

pub(crate) fn parse_reaclib_handle<'a>(
    nuclides: &'a NuclideCatalog,
    handle: &str,
) -> Option<(Vec<&'a NuclideEntry>, Vec<&'a NuclideEntry>)> {
    let rest = handle.trim().strip_prefix("r_")?;
    let mut in_isos: Vec<&'a NuclideEntry> = Vec::with_capacity(4);
    let mut out_isos: Vec<&'a NuclideEntry> = Vec::with_capacity(4);
    let mut doing_in = true;

    let light_carrier = |b: u8| -> Option<Option<&'static str>> {
        match b {
            b'p' => Some(Some("h1")),
            b'a' => Some(Some("he4")),
            b'n' => Some(Some("neut")),
            b'g' => Some(None),
            _ => None,
        }
    };

    for tok in rest.split('_') {
        let iso_name = if tok == "prot" { "h1" } else { tok };
        if let Some(entry) = nuclides.get_by_name(iso_name) {
            if doing_in {
                in_isos.push(entry);
            } else {
                out_isos.push(entry);
            }
        } else if doing_in {
            let bytes = tok.as_bytes();
            if bytes.len() == 2 {
                if let (Some(ex_in), Some(ex_out)) =
                    (light_carrier(bytes[0]), light_carrier(bytes[1]))
                {
                    if let Some(in_name) = ex_in {
                        if in_isos.len() != 1 {
                            return None;
                        }
                        let ex = nuclides.get_by_name(in_name)?;
                        if in_isos[0].z >= ex.z {
                            in_isos.insert(0, ex);
                        } else {
                            in_isos.push(ex);
                        }
                    }
                    doing_in = false;
                    if let Some(out_name) = ex_out {
                        out_isos.push(nuclides.get_by_name(out_name)?);
                    }
                    continue;
                }
            }
            doing_in = false;
        } else {
            return None;
        }
    }
    if in_isos.is_empty() || out_isos.is_empty() {
        return None;
    }
    Some((in_isos, out_isos))
}

pub(crate) fn compute_reaclib_rev_coeffs(
    in_isos: &[&NuclideEntry],
    out_isos: &[&NuclideEntry],
    fac: f64,
) -> (f64, f64, [f64; 24]) {
    // `rates/private/reaclib_support.f90:204-262` (`compute_rev_ratio`)
    let m_in: f64 = in_isos.iter().map(|e| e.w).product();
    let m_out: f64 = out_isos.iter().map(|e| e.w).product();
    let g_in: f64 = in_isos.iter().map(|e| 2.0 * e.spin + 1.0).product();
    let g_out: f64 = out_isos.iter().map(|e| 2.0 * e.spin + 1.0).product();
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let inv_exp = (in_isos.len() as i32) - (out_isos.len() as i32);
    let inv_c1 = compute_rev_ratio_c1_with_fac(
        m_in, g_in, m_out, g_out, inv_exp, fac, true,
    );

    let sum1: f64 = in_isos.iter().map(|e| e.binding_energy).sum();
    let sum2: f64 = out_isos.iter().map(|e| e.binding_energy).sum();
    let inv_c2 = (sum1 - sum2) * MEV_TO_ERGS / BOLTZM / 1.0e9;

    let mut inv_part = [1.0_f64; 24];
    for (k, slot) in inv_part.iter_mut().enumerate() {
        let p_in: f64 = in_isos.iter().map(|e| e.pfcn[k]).product();
        let p_out: f64 = out_isos.iter().map(|e| e.pfcn[k]).product();
        *slot = p_in / p_out;
    }
    (inv_c1, inv_c2, inv_part)
}
