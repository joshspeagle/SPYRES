// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared strict verdict helper for end-of-run `extras_after_evolve` checks.
//!
//! Every check prints `(number checked, value, limit, GOOD or BAD)`; zero
//! checked is `BAD`; and `BAD` returns `Err` so the run exits non-zero.

use spyres_next_engine::state::State;
use spyres_next_star::consts::{G, M_SUN};
use spyres_next_star::hooks::{CheckVerdict, Ending};
use spyres_next_star::species::Species;

/// One numerical range check `[low, high]`.
#[derive(Debug, Clone, Copy)]
pub struct RangeCheck {
    /// Human-readable quantity name.
    pub name: &'static str,
    /// Measured value.
    pub value: f64,
    /// Lower bound (inclusive).
    pub low: f64,
    /// Upper bound (inclusive).
    pub high: f64,
}

/// Evaluates `checks`, prints `(checked, value, limit, GOOD|BAD)` lines, and
/// returns `Err` if `checks` is empty, any check is out of range/non-finite,
/// or any required check field was unavailable (`missing`).
///
/// # Errors
/// Returns a descriptive error string when the verdict is `BAD`.
pub fn evaluate_checks(
    case: &str,
    checks: &[RangeCheck],
    missing: &[&'static str],
) -> Result<Ending, String> {
    let checked = checks.len();
    let mut bad = checked == 0 || !missing.is_empty();
    let mut lines = Vec::with_capacity(checks.len() + missing.len() + 1);
    let mut values = Vec::with_capacity(checks.len() + 1);
    values.push(("checked", checked as f64));
    for c in checks {
        let ok = c.value.is_finite() && c.low <= c.value && c.value <= c.high;
        if !ok {
            bad = true;
        }
        let v = if ok { "GOOD" } else { "BAD" };
        let ln = format!(
            "{case}: {n} = {val:.6e}, limit [{lo:.6e}, {hi:.6e}], {v}",
            n = c.name,
            val = c.value,
            lo = c.low,
            hi = c.high,
        );
        eprintln!("{ln}");
        lines.push(ln);
        values.push((c.name, c.value));
    }
    for m in missing {
        let ln = format!("{case}: {m} unavailable on EndView, 0 checked, BAD");
        eprintln!("{ln}");
        lines.push(ln);
    }
    let summary = format!(
        "{case}: {checked} checked, {} missing, {}",
        missing.len(),
        if bad { "BAD" } else { "GOOD" }
    );
    eprintln!("{summary}");
    lines.push(summary);
    Ok(Ending {
        values,
        lines,
        verdict: if bad {
            CheckVerdict::Failed
        } else {
            CheckVerdict::Passed
        },
    })
}

/// Safe base-10 log matching MESA's `safe_log10` (`-99` for non-positive).
#[must_use]
pub fn safe_log10(x: f64) -> f64 {
    if x > 0.0 && x.is_finite() {
        x.log10()
    } else {
        -99.0
    }
}

/// Enclosed mass (g) at each zone center from center out, indexed like `state`
/// (surface `k = 0` to center `k = nz - 1`).
#[must_use]
pub fn enclosed_masses(state: &State) -> Vec<f64> {
    let nz = state.n_zones();
    let mut m = vec![0.0; nz];
    let mut acc = state.inner.m;
    for k in (0..nz).rev() {
        acc += state.dm[k];
        m[k] = acc;
    }
    m
}

/// Finds `(k_surf, k_cntr)` spanning `[m_lo_msun, m_hi_msun]` (inclusive in
/// MESA surface-first indexing `k_surf <= k_cntr`), matching
/// `run_star_extras.f90`.
#[must_use]
pub fn mass_window(
    m_g: &[f64],
    m_lo_msun: f64,
    m_hi_msun: f64,
) -> Option<(usize, usize)> {
    let mut k_cntr = None;
    let mut k_surf = None;
    for (k, &m) in m_g.iter().enumerate().rev() {
        if m > m_lo_msun * M_SUN && k_cntr.is_none() {
            k_cntr = Some(k);
        }
        if m > m_hi_msun * M_SUN && k_surf.is_none() {
            k_surf = Some(k);
        }
    }
    let (ks, kc) = (k_surf?, k_cntr?);
    (ks <= kc).then_some((ks, kc))
}

/// Mass-weighted average of `vals[ks..=kc]` weighted by `dm[ks..=kc]`.
#[must_use]
pub fn mass_avg(vals: &[f64], dm: &[f64], ks: usize, kc: usize) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for k in ks..=kc {
        num += vals[k] * dm[k];
        den += dm[k];
    }
    if den > 0.0 {
        num / den
    } else {
        f64::NAN
    }
}

/// Total angular momentum (g cm^2 s^-1) from `state.j_rot` and `state.dm`.
#[must_use]
pub fn total_j(state: &State) -> Option<f64> {
    let j = state.j_rot.as_ref()?;
    let mut tot = 0.0;
    for (k, &dm) in state.dm.iter().enumerate() {
        tot += j[k] * dm;
    }
    Some(tot)
}

/// `he_core_omega` (rad s^-1) matching MESA's `get_core_info` +
/// `get_info_at_q` (`report.f90:1170-1184, 1215-1360`) at the default
/// boundaries (`he_core_boundary_h1_fraction = 0.1`,
/// `min_boundary_fraction = 0.1`). Returns `None` if rotation is off or no
/// helium core boundary is found.
#[must_use]
pub fn he_core_omega(state: &State, species: &Species) -> Option<f64> {
    let nz = state.n_zones();
    if nz == 0 || state.j_rot.is_none() {
        return None;
    }
    let ns = state.x.n_species();
    let h1 = species.h1;
    let he4 = species.he4;
    let total: f64 = state.dm.iter().sum();
    if !(total > 0.0) {
        return None;
    }
    let mut dq = vec![0.0; nz];
    let mut q = vec![0.0; nz];
    let mut acc = 1.0;
    for k in 0..nz {
        dq[k] = state.dm[k] / total;
        q[k] = acc;
        acc -= dq[k];
    }
    let hit = (0..nz)
        .find(|&k| state.x.get(h1, k) <= 0.1 && state.x.get(he4, k) >= 0.1)?;
    if hit == 0 || hit + 1 >= nz {
        return state.omega(hit, state.ln_r[hit].exp());
    }
    let maxloc = |col: usize| -> usize {
        let mut best = 0;
        let mut best_x = state.x.get(0, col);
        for j in 1..ns {
            let v = state.x.get(j, col);
            if v > best_x {
                best_x = v;
                best = j;
            }
        }
        best
    };
    let jm1 = maxloc(hit - 1);
    let j00 = maxloc(hit);
    let qm1 = q[hit - 1] - 0.5 * dq[hit - 1];
    let q00 = q[hit] - 0.5 * dq[hit];
    let dm1 = state.x.get(j00, hit - 1) - state.x.get(jm1, hit - 1);
    let d00 = state.x.get(j00, hit) - state.x.get(jm1, hit);
    let core_q = if dm1 * d00 > 0.0 || (dm1 == 0.0 && d00 == 0.0) {
        0.5 * (qm1 + q00)
    } else if dm1 == 0.0 {
        qm1
    } else if d00 == 0.0 {
        q00
    } else {
        let t = -dm1 / (d00 - dm1);
        qm1 + t * (q00 - qm1)
    };
    let alfa = if dq[hit] > 0.0 {
        ((core_q - q[hit + 1]) / dq[hit]).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let w0 = state.omega(hit, state.ln_r[hit].exp())?;
    let w1 = state.omega(hit + 1, state.ln_r[hit + 1].exp())?;
    Some(alfa * w0 + (1.0 - alfa) * w1)
}

/// Parses a Fortran float literal (`1d-4` -> `1e-4`).
#[must_use]
pub fn parse_fortran_f64(raw: &str) -> Option<f64> {
    let s = raw.trim().replace(['D', 'd'], "e");
    s.parse::<f64>().ok()
}

/// Unused helper guard: Keplerian orbital angular momentum scale uses `G`.
#[allow(dead_code)]
const _KEEP_G: f64 = G;

#[cfg(test)]
mod tests {
    use super::{evaluate_checks, RangeCheck};
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn evaluate_checks_enforces_good_bad_and_zero_checked() {
        let zero = evaluate_checks("demo", &[], &[]).expect("ending");
        assert_eq!(zero.verdict, CheckVerdict::Failed);
        assert!(zero.lines.last().unwrap().contains("0 checked"));
        assert!(zero.lines.last().unwrap().contains("BAD"));

        let ok = evaluate_checks(
            "demo",
            &[RangeCheck {
                name: "x",
                value: 1.5,
                low: 1.0,
                high: 2.0,
            }],
            &[],
        )
        .expect("in range");
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("GOOD"), "{}", ok.lines[0]);
        assert!(ok.lines[1].contains("1 checked"), "{}", ok.lines[1]);

        let bad = evaluate_checks(
            "demo",
            &[RangeCheck {
                name: "x",
                value: 3.0,
                low: 1.0,
                high: 2.0,
            }],
            &[],
        )
        .expect("ending");
        assert_eq!(bad.verdict, CheckVerdict::Failed);
        assert!(bad.lines.last().unwrap().contains("1 checked"));
        assert!(bad.lines.last().unwrap().contains("BAD"));
    }
}
