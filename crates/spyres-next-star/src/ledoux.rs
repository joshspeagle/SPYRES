// SPDX-License-Identifier: GPL-3.0-or-later
//! The composition term of the Ledoux criterion (`#2225`, P3a).
//!
//! Under the Ledoux criterion a face is convective where
//! `grad_rad > grad_L = grad_ad + B`. MESA takes `B` from the Brunt
//! composition term in the form of Brassard et al. (1991), as written by
//! M. H. Montgomery (`do_brunt_B_MHM_form`, `star/private/brunt.f90:184-
//! 333`): at face `k`, with face temperature and density interpolated by
//! mass,
//!
//! `B_k = (ln P(rho_f, T_f, X_k) - ln P(rho_f, T_f, X_{k-1})) /
//! (ln P_{k-1} - ln P_k) / chi_T,f`,
//!
//! the change of pressure that the composition change alone makes at
//! fixed density and temperature, over the pressure change across the
//! face. Where the pressure does not fall outward, the denominator is the
//! hydrostatic `d ln P / dm * dm_bar` (`brunt.f90:298-304`). `B_0 = 0`.
//! MESA then smooths `B` with binomial weights over `2n + 1` cells in each
//! run of faces where `|B| >= threshold` (`threshold_smoothing`,
//! `star/private/star_utils.f90:2777-2887`), with
//! `num_cells_for_smooth_gradL_composition_term` and
//! `threshold_for_smooth_gradL_composition_term`, and uses the smoothed
//! value as `gradL_composition_term` (`star/private/hydro_vars.f90:
//! 1079-1095`). Mass corrections (`use_mass_corrections`, off by default)
//! are not ported.
//!
//! MESA computes the term once at the start of a step and holds it through
//! the structure solve (`skip_grads = .true.` in the solver's variable
//! update, `star/private/solver_support.f90:831`), while it re-evaluates
//! mixing-length theory at every iterate with the held term. The mixing
//! component computes it from the state its first pass of a try receives
//! (the start of the step) and publishes it in [`FaceTerms`]; the
//! structure equations read it in `prepare_structure`.
//!
//! The kernels are written in MESA's order of operations and are generic
//! in the math policy, so a test can run them with MESA's elementary
//! functions against the frozen engine bit for bit; the EOS enters as a
//! closure.

use std::sync::{Arc, Mutex};

use spyres_next_num::MathPolicy;

/// The try a held composition term belongs to: model number, start age
/// (s) and step (s) of the state its first pass received.
pub type TryStamp = (u64, f64, f64);

/// A held composition term with its try.
pub type HeldTerm = (TryStamp, Vec<f64>);

/// The held composition term of one try, shared between the mixing
/// component (writer) and the structure equations (reader), stamped with
/// its try. Two handles are equal when they share the same table.
#[derive(Debug, Clone, Default)]
pub struct FaceTerms(pub Arc<Mutex<Option<HeldTerm>>>);

impl PartialEq for FaceTerms {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl FaceTerms {
    /// Replaces the held term (one entry per face, `nz` entries) with the
    /// term of the try `stamp`.
    ///
    /// # Errors
    ///
    /// Returns a message when the lock is poisoned.
    pub fn publish(
        &self,
        stamp: TryStamp,
        glc: Vec<f64>,
    ) -> Result<(), String> {
        let mut g = self
            .0
            .lock()
            .map_err(|_| "Ledoux face terms: poisoned lock".to_owned())?;
        *g = Some((stamp, glc));
        Ok(())
    }

    /// A copy of the held term for the try `stamp` of a star of `nz`
    /// zones.
    ///
    /// # Errors
    ///
    /// Returns a message when the held term belongs to another try or
    /// mesh (the mixing did not run in this try before the structure
    /// solve), or when the lock is poisoned.
    pub fn held(&self, stamp: TryStamp, nz: usize) -> Result<Vec<f64>, String> {
        let g = self
            .0
            .lock()
            .map_err(|_| "Ledoux face terms: poisoned lock".to_owned())?;
        match &*g {
            #[allow(clippy::float_cmp)]
            Some((s, v))
                if s.0 == stamp.0
                    && s.1 == stamp.1
                    && s.2 == stamp.2
                    && v.len() == nz =>
            {
                Ok(v.clone())
            }
            _ => Err(format!(
                "Ledoux face terms: no term of this try (model {}, age {:e} \
                 s, dt {:e} s, {nz} zones); the mixing must compute it \
                 before the structure solve",
                stamp.0, stamp.1, stamp.2
            )),
        }
    }
}

/// Smoothing of the composition term, with MESA's defaults
/// (`num_cells_for_smooth_gradL_composition_term = 3`,
/// `threshold_for_smooth_gradL_composition_term = 0`,
/// `star/defaults/controls.defaults`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smoothing {
    /// Half-width `n` of the binomial window (`0`: no smoothing).
    pub num_cells: usize,
    /// Only runs of faces with `|B| >= threshold` are smoothed.
    pub threshold: f64,
}

impl Default for Smoothing {
    fn default() -> Self {
        Self {
            num_cells: 3,
            threshold: 0.0,
        }
    }
}

/// Inputs of [`brunt_b`], cell `k` and its outer face `k` (surface first,
/// MESA's order with 0-based indices).
#[derive(Debug, Clone, Copy)]
pub struct BruntIn<'a> {
    /// Interpolation weights of the cells (MESA's `dq`; any common scale).
    pub dq: &'a [f64],
    /// Cell temperature (K).
    pub t: &'a [f64],
    /// Cell density (g cm^-3).
    pub rho: &'a [f64],
    /// Cell `chi_T`.
    pub chi_t: &'a [f64],
    /// Cell EOS pressure (dyn cm^-2).
    pub peos: &'a [f64],
    /// Cell `ln P_eos`.
    pub ln_peos: &'a [f64],
    /// Mass inside face `k` (g).
    pub m: &'a [f64],
    /// Radius of face `k` (cm).
    pub r: &'a [f64],
    /// Mass associated with face `k`, `(dm_{k-1} + dm_k) / 2` (g).
    pub dm_bar: &'a [f64],
    /// Gravitational constant of face `k` (cgs; MESA's `cgrav(k)`,
    /// [`crate::cgrav`]); empty: [`crate::consts::G`] at every face.
    pub cgrav: &'a [f64],
    /// Mass fractions, cell-major: cell `k` is `xa[k*ns..(k+1)*ns]`.
    pub xa: &'a [f64],
    /// Species per cell.
    pub ns: usize,
}

/// MESA's `get_face_values` (`star/private/star_utils.f90:2046-2060`) at
/// face `k >= 1`: `(v_k dq_{k-1} + v_{k-1} dq_k) / (dq_{k-1} + dq_k)`.
#[inline]
fn face_value(v: &[f64], dq: &[f64], k: usize) -> f64 {
    let dq_sum = dq[k - 1] + dq[k];
    (v[k] * dq[k - 1] + v[k - 1] * dq[k]) / dq_sum
}

/// Unsmoothed `brunt_B` at every face (`do_brunt_B_MHM_form` and
/// `get_brunt_B`, `star/private/brunt.f90:184-333`), with `B_0 = 0`.
///
/// `ln_pgas(rho, t, xa)` returns the EOS `ln P_gas` at density `rho`,
/// temperature `t` and mass fractions `xa`. Faces whose two cells hold
/// bit-identical mass fractions skip both EOS calls: MESA's two calls then
/// return the same value and `B` is `0 / (dlnP chi_T)` exactly, which is
/// what this returns.
///
/// # Errors
///
/// Returns a message when an input slice is shorter than the star, when
/// the face temperature or density has no finite logarithm, when the EOS
/// fails, or when `B` is not finite (MESA's `ierr` paths,
/// `brunt.f90:262-280`, `:311-326`).
pub fn brunt_b<P: MathPolicy, F>(
    inp: &BruntIn<'_>,
    mut ln_pgas: F,
) -> Result<Vec<f64>, String>
where
    F: FnMut(f64, f64, &[f64]) -> Result<f64, String>,
{
    let nz = inp.dq.len();
    let ns = inp.ns;
    for (name, len) in [
        ("t", inp.t.len()),
        ("rho", inp.rho.len()),
        ("chi_t", inp.chi_t.len()),
        ("peos", inp.peos.len()),
        ("ln_peos", inp.ln_peos.len()),
        ("m", inp.m.len()),
        ("r", inp.r.len()),
        ("dm_bar", inp.dm_bar.len()),
    ] {
        if len < nz {
            return Err(format!("brunt_b: {name} has {len} of {nz} cells"));
        }
    }
    if inp.xa.len() < nz * ns {
        return Err(format!(
            "brunt_b: xa has {} of {} entries",
            inp.xa.len(),
            nz * ns
        ));
    }
    let mut b = vec![0.0; nz];
    for (k, bk) in b.iter_mut().enumerate().skip(1) {
        *bk = brunt_b_face::<P, F>(inp, k, &mut ln_pgas)?;
    }
    Ok(b)
}

/// [`brunt_b`] at face `k >= 1` alone, the same operations in the same
/// order; reads cells `k - 1` and `k` of `inp` and nothing else (the
/// caller checks the slice lengths).
///
/// # Errors
///
/// As [`brunt_b`], for this face.
pub(crate) fn brunt_b_face<P: MathPolicy, F>(
    inp: &BruntIn<'_>,
    k: usize,
    ln_pgas: &mut F,
) -> Result<f64, String>
where
    F: FnMut(f64, f64, &[f64]) -> Result<f64, String>,
{
    let ns = inp.ns;
    // `crad` of `const_def` (erg cm^-3 K^-4).
    let crad = crate::consts::A_RAD;
    let t_face = face_value(inp.t, inp.dq, k);
    let rho_face = face_value(inp.rho, inp.dq, k);
    let chi_t_face = face_value(inp.chi_t, inp.dq, k);
    let log_t = P::log10(t_face);
    let log_rho = P::log10(rho_face);
    if !log_t.is_finite() || !log_rho.is_finite() {
        return Err(format!(
            "brunt_b: face {k} has logT {log_t}, logRho {log_rho}"
        ));
    }
    let prad_face = crad * t_face * t_face * t_face * t_face / 3.0;
    let xa_own = &inp.xa[k * ns..(k + 1) * ns];
    let xa_out = &inp.xa[(k - 1) * ns..k * ns];
    let same = xa_own
        .iter()
        .zip(xa_out)
        .all(|(a, c)| a.to_bits() == c.to_bits());
    let (ln_p1, ln_p2) = if same {
        (0.0, 0.0)
    } else {
        // MESA's `lnP1` with `xa(:, k)`, `lnP2` with `xa(:, k-1)`.
        let own = P::ln(prad_face + P::exp(ln_pgas(rho_face, t_face, xa_own)?));
        let out = P::ln(prad_face + P::exp(ln_pgas(rho_face, t_face, xa_out)?));
        (own, out)
    };
    let mut delta_lnp = inp.ln_peos[k - 1] - inp.ln_peos[k];
    if delta_lnp > -1e-50 {
        let alfa = inp.dq[k - 1] / (inp.dq[k - 1] + inp.dq[k]);
        let p_point = alfa * inp.peos[k] + (1.0 - alfa) * inp.peos[k - 1];
        let r = inp.r[k];
        let dlnp_dm = -crate::cgrav::at(inp.cgrav, k) * inp.m[k]
            / (crate::consts::FOUR_PI * (r * r * r * r) * p_point);
        delta_lnp = dlnp_dm * inp.dm_bar[k];
    }
    let bk = (ln_p1 - ln_p2) / delta_lnp / chi_t_face;
    if !bk.is_finite() {
        return Err(format!("brunt_b: bad B at face {k}: {bk}"));
    }
    Ok(bk)
}

/// Binomial-weighted smoothing over `2 ns + 1` cells, end points kept
/// (`weighted_smoothing`, `star/private/star_utils.f90:2777-2830`, with
/// `preserve_sign = .false.` as both callers here pass it).
// The loops keep MESA's index form (`star_utils.f90:2799-2826`).
#[allow(clippy::needless_range_loop)]
pub fn weighted_smoothing(dd: &mut [f64], ns: usize) {
    let n = dd.len();
    let old = dd.to_vec();
    let weight = smoothing_weights(ns);
    for i in 1..n.saturating_sub(1) {
        let mut sweight = 0.0_f64;
        let mut v = 0.0_f64;
        for j in (i.saturating_sub(ns)..=i).rev() {
            let k = ns + j - i;
            sweight += weight[k];
            v += old[j] * weight[k];
        }
        for j in i + 1..=(i + ns).min(n - 1) {
            let k = ns + j - i;
            sweight += weight[k];
            v += old[j] * weight[k];
        }
        if sweight > 0.0 {
            let inv = 1.0 / sweight;
            v *= inv;
        }
        dd[i] = v;
    }
}

/// [`weighted_smoothing`] of each run of entries with `|dd| >= thresh`
/// (`threshold_smoothing`, `star/private/star_utils.f90:2833-2887`).
pub fn threshold_smoothing(dd: &mut [f64], thresh: f64, ns: usize) {
    let n = dd.len();
    let mut in_region = false;
    let mut i_a = 0;
    for i in 0..n {
        if in_region {
            if dd[i].abs() < thresh {
                let i_b = i - 1;
                if i_b > i_a {
                    weighted_smoothing(&mut dd[i_a..=i_b], ns);
                }
                in_region = false;
            }
        } else if dd[i].abs() >= thresh {
            i_a = i;
            in_region = true;
        }
    }
    if in_region {
        let i_b = n - 1;
        if i_b > i_a {
            weighted_smoothing(&mut dd[i_a..=i_b], ns);
        }
    }
}

/// The binomial weights of [`weighted_smoothing`] with half-width `ns`,
/// formed in the same order.
#[must_use]
pub fn smoothing_weights(ns: usize) -> Vec<f64> {
    let mweight = 2 * ns + 1;
    let mut weight = vec![0.0_f64; mweight];
    weight[0] = 1.0;
    for i in 0..mweight - 1 {
        for j in (1..=i + 1).rev() {
            weight[j] += weight[j - 1];
        }
    }
    weight
}

/// Entry `k` of [`composition_term`] of `b`, bit for bit, from the
/// entries of `b` in `k - ns ..= k + ns` alone (`ns = s.num_cells`;
/// `weight`: [`smoothing_weights`] of `ns`). Entries outside that window
/// are not read, so they may be unset.
///
/// [`threshold_smoothing`] smooths each run of entries with
/// `|b| >= threshold` on its own and keeps the run's two ends; within a
/// run [`weighted_smoothing`] reads at most `ns` entries on either side,
/// clipped to the run. Whether `k` is in a run, is one of its ends, and
/// where the run is clipped within the window are all decided by the
/// window's entries, and the sums are taken in the same order.
#[must_use]
pub fn composition_term_at(
    b: &[f64],
    k: usize,
    s: Smoothing,
    weight: &[f64],
) -> f64 {
    let ns = s.num_cells;
    let n = b.len();
    let above = |j: usize| b[j].abs() >= s.threshold;
    if ns == 0 || !above(k) {
        return b[k];
    }
    // Run ends, as threshold_smoothing finds them, clipped to the window.
    let (lo, hi) = (k.saturating_sub(ns), (k + ns).min(n - 1));
    let mut run_lo = k;
    while run_lo > lo && above(run_lo - 1) {
        run_lo -= 1;
    }
    let mut run_hi = k;
    while run_hi < hi && above(run_hi + 1) {
        run_hi += 1;
    }
    let first = k == 0 || !above(k - 1);
    let last = k == n - 1 || !above(k + 1);
    if first || last {
        return b[k];
    }
    let mut sweight = 0.0_f64;
    let mut v = 0.0_f64;
    for j in (run_lo..=k).rev() {
        let w = weight[ns + j - k];
        sweight += w;
        v += b[j] * w;
    }
    for j in k + 1..=run_hi {
        let w = weight[ns + j - k];
        sweight += w;
        v += b[j] * w;
    }
    if sweight > 0.0 {
        let inv = 1.0 / sweight;
        v *= inv;
    }
    v
}

/// `gradL_composition_term` from the unsmoothed `brunt_B`
/// (`compute_smoothed_brunt_B`, `star/private/hydro_vars.f90:1122-1133`).
#[must_use]
pub fn composition_term(b: &[f64], s: Smoothing) -> Vec<f64> {
    let mut g = b.to_vec();
    if s.num_cells > 0 {
        threshold_smoothing(&mut g, s.threshold, s.num_cells);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::{threshold_smoothing, weighted_smoothing};

    #[test]
    fn smoothing_keeps_a_constant_profile_exactly() {
        let mut v = vec![0.375; 17];
        weighted_smoothing(&mut v, 3);
        assert!(v.iter().all(|x| x.to_bits() == 0.375_f64.to_bits()));
    }

    #[test]
    fn threshold_smoothing_leaves_entries_below_the_threshold_alone() {
        let mut v = vec![0.0, 0.5, 0.01, 0.4, 0.8, 0.2, 0.001];
        let before = v.clone();
        threshold_smoothing(&mut v, 0.1, 2);
        // Runs: [1] (single, untouched) and [3, 4, 5] (ends untouched).
        for k in [0, 1, 2, 3, 5, 6] {
            assert_eq!(v[k].to_bits(), before[k].to_bits(), "entry {k}");
        }
        // Weights 1 4 6 4 1, own entry first, then inward, then outward.
        let expect: f64 = (0.8 * 6.0 + 0.4 * 4.0 + 0.2 * 4.0) * (1.0 / 14.0);
        assert_eq!(v[4].to_bits(), expect.to_bits());
    }
}
