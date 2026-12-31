// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab diagnostics: which cell and variable set each error estimate.
//!
//! Estimators write short records here as they run; a driver reads and
//! clears them once per step. Process-wide, for lab runs only. Off until a
//! driver that reads the records turns it on ([`enable`]), so a run nobody
//! reads pays nothing for them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static RECORDS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Turns recording on or off (off by default).
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether records are kept; estimators skip building them otherwise.
#[must_use]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Replaces the record under `key`.
pub fn set(key: &'static str, value: String) {
    if !enabled() {
        return;
    }
    if let Ok(mut r) = RECORDS.lock() {
        if let Some(e) = r.iter_mut().find(|e| e.0 == key) {
            e.1 = value;
        } else {
            r.push((key, value));
        }
    }
}

/// Takes all records (latest value per key), leaving none.
#[must_use]
pub fn take() -> Vec<(&'static str, String)> {
    RECORDS
        .lock()
        .map(|mut r| std::mem::take(&mut *r))
        .unwrap_or_default()
}

/// Index of the largest entry and the sums of the entries outside the
/// `drops` largest (each), as fractions of the total (`1` when the total
/// is zero). One selection serves every count: ties rank by lower index,
/// and the largest entries are added in descending order, as a stable
/// descending sort would give.
#[must_use]
pub fn concentration<const K: usize>(
    c: &[f64],
    drops: [usize; K],
) -> (usize, [f64; K]) {
    let total: f64 = c.iter().sum();
    let rank = |a: &usize, b: &usize| c[*b].total_cmp(&c[*a]).then(a.cmp(b));
    // At least one kept, for the index of the largest entry.
    let keep = drops.iter().copied().max().unwrap_or(0).max(1).min(c.len());
    let mut idx: Vec<usize> = (0..c.len()).collect();
    if keep > 0 && keep < idx.len() {
        idx.select_nth_unstable_by(keep - 1, rank);
    }
    idx.truncate(keep);
    idx.sort_unstable_by(rank);
    let rest = drops.map(|d| {
        let top: f64 = idx.iter().take(d).map(|i| c[*i]).sum();
        if total > 0.0 {
            (total - top) / total
        } else {
            1.0
        }
    });
    (idx.first().copied().unwrap_or(0), rest)
}

static CORE_EDGE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
static EXCLUDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static EDGE_PROBE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Diagnostic only: leave cells within `half_width` of the convective-core
/// edge out of the time and burn estimates (`0`: off).
pub fn set_edge_exclusion(half_width: usize) {
    EXCLUDE.store(half_width, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostic only: record `D(b)` (`excess` over `edge +- 10`, zero count, and
/// fixed-structure slope `k0`) from `edge.rs` (`STAR_EDGE_PROBE=1`).
pub fn set_edge_probe(on: bool) {
    EDGE_PROBE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `STAR_EDGE_PROBE` is enabled.
#[must_use]
pub fn edge_probe() -> bool {
    EDGE_PROBE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Records the innermost radiative face (the convective-core edge).
pub fn set_core_edge(face: usize) {
    CORE_EDGE.store(face, std::sync::atomic::Ordering::Relaxed);
}

/// Returns the recorded convective-core edge face (`usize::MAX` if unset).
#[must_use]
pub fn core_edge() -> usize {
    CORE_EDGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether cell `k` is excluded from the estimates.
#[must_use]
pub fn excluded(k: usize) -> bool {
    let w = EXCLUDE.load(std::sync::atomic::Ordering::Relaxed);
    let e = CORE_EDGE.load(std::sync::atomic::Ordering::Relaxed);
    w > 0 && e != usize::MAX && k + w >= e && k <= e + w
}

static HE4_INDEX: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
type ConvMixState = (Vec<(f64, f64)>, f64);
static CONV_MIX_STATE: Mutex<Option<ConvMixState>> = Mutex::new(None);

/// Records the `he4` species index for print-only `follow` diagnostics
/// (`usize::MAX` if absent).
pub fn set_he4_index(idx: Option<usize>) {
    HE4_INDEX.store(
        idx.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Returns the recorded `he4` species index, if set.
#[must_use]
pub fn he4_index() -> Option<usize> {
    let idx = HE4_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (idx != usize::MAX).then_some(idx)
}

/// Whether `conv_layers_mix` is active for the current rotating step.
#[must_use]
pub fn conv_mix_active() -> bool {
    enabled() && CONV_MIX_STATE.lock().is_ok_and(|g| g.is_some())
}

/// Contiguous convective runs `(m_bot, m_top)` in `Msun` on faces `1..dm.len()`,
/// ordered innermost first.
#[must_use]
pub fn conv_layers(
    dm: &[f64],
    m_inner: f64,
    is_conv: impl Fn(usize) -> bool,
) -> Vec<(f64, f64)> {
    let nz = dm.len();
    if nz < 2 {
        return Vec::new();
    }
    let msun = crate::consts::M_SUN;
    let mut layers = Vec::new();
    let mut m = m_inner;
    let mut run_bot: Option<f64> = None;
    for k in (1..nz).rev() {
        m += dm[k];
        if is_conv(k) {
            if run_bot.is_none() {
                run_bot = Some(m);
            }
        } else if let Some(bot) = run_bot.take() {
            layers.push((bot / msun, m / msun));
        }
    }
    if let Some(bot) = run_bot {
        layers.push((bot / msun, (m + dm[0]) / msun));
    }
    layers
}

/// Formats convective layers as `[(m_bot..m_top),...]` in `Msun`.
#[must_use]
pub fn fmt_conv_layers(layers: &[(f64, f64)]) -> String {
    let mut s = String::from("[");
    for (i, &(b, t)) in layers.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        use std::fmt::Write;
        let _ = write!(s, "({b:.4}..{t:.4})");
    }
    s.push(']');
    s
}

/// Largest boundary shift (`Msun`) between `mix` and `end` convective layers.
/// Overlapping layers pair greedily by maximum overlap; unmatched layers
/// contribute their full width.
#[must_use]
pub fn conv_swing_max_dm(mix: &[(f64, f64)], end: &[(f64, f64)]) -> f64 {
    let mut used_end = vec![false; end.len()];
    let mut max_dm = 0.0_f64;
    for &(mb, mt) in mix {
        let mut best: Option<(usize, f64)> = None;
        for (j, &(eb, et)) in end.iter().enumerate() {
            if used_end[j] {
                continue;
            }
            let ov = mt.min(et) - mb.max(eb);
            if ov > 0.0 && best.is_none_or(|(_, bo)| ov > bo) {
                best = Some((j, ov));
            }
        }
        if let Some((j, _)) = best {
            used_end[j] = true;
            let (eb, et) = end[j];
            max_dm = max_dm.max((eb - mb).abs()).max((et - mt).abs());
        } else {
            max_dm = max_dm.max((mt - mb).abs());
        }
    }
    for (j, &(eb, et)) in end.iter().enumerate() {
        if !used_end[j] {
            max_dm = max_dm.max((et - eb).abs());
        }
    }
    max_dm
}

/// Records `conv_layers_mix` and caches it for the end-of-step `conv_swing`.
pub fn set_conv_layers_mix(layers: Vec<(f64, f64)>, mc_mix_msun: f64) {
    if !enabled() {
        return;
    }
    set("conv_layers_mix", fmt_conv_layers(&layers));
    if let Ok(mut g) = CONV_MIX_STATE.lock() {
        *g = Some((layers, mc_mix_msun));
    }
}

/// Records `conv_layers_end` and `conv_swing` comparing against the step's
/// cached `conv_layers_mix` (if any), then clears the cache.
pub fn record_conv_layers_end(end: &[(f64, f64)], mc_end_msun: f64) {
    if !enabled() {
        return;
    }
    set("conv_layers_end", fmt_conv_layers(end));
    let prev = CONV_MIX_STATE.lock().ok().and_then(|mut g| g.take());
    if let Some((mix, mc_mix)) = prev {
        let max_dm = conv_swing_max_dm(&mix, end);
        set(
            "conv_swing",
            format!(
                "n_mix={} n_end={} max_dm={max_dm:.4e} core={mc_mix:.4}->{mc_end_msun:.4}",
                mix.len(),
                end.len(),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_layers_and_swing_track_multiple_layers() {
        let msun = crate::consts::M_SUN;
        // 6 cells (1 Msun each), faces 1..6: convect at k=5,4 and k=2.
        let dm = vec![msun; 6];
        let conv = [false, false, true, false, true, true];
        let mix = conv_layers(&dm, 0.0, |k| conv[k]);
        assert_eq!(mix, vec![(1.0, 3.0), (4.0, 5.0)]);
        assert_eq!(
            fmt_conv_layers(&mix),
            "[(1.0000..3.0000),(4.0000..5.0000)]"
        );
        let end = vec![(1.0, 3.4), (4.2, 4.9)];
        assert!((conv_swing_max_dm(&mix, &end) - 0.4).abs() < 1e-12);
        // Unmatched appearing layer contributes full width.
        let end2 = vec![(1.0, 3.0), (4.0, 5.0), (5.0, 5.7)];
        assert!((conv_swing_max_dm(&mix, &end2) - 0.7).abs() < 1e-12);
    }
}
