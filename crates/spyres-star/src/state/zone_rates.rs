// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-zone reaction rates `s% raw_rate`, `s% screened_rate`,
//! `s% eps_nuc_rate` and `s% eps_neu_rate` (`star_data/public/
//! star_data_step_work.inc`), stored by `save_rates` after each `net_get`
//! (`star/private/net.f90:266, 790-811`) and read by the rate columns of
//! `history_getval` and `getval_for_profile`.

/// Which per-zone rate array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoneRateKind {
    /// `s% raw_rate`.
    Raw = 0,
    /// `s% screened_rate`.
    Screened = 1,
    /// `s% eps_nuc_rate`.
    EpsNuc = 2,
    /// `s% eps_neu_rate`.
    EpsNeu = 3,
}

/// The four rate arrays, zone-major: zone `k` holds `[raw | screened |
/// eps_nuc | eps_neu]`, each `num_reactions` long.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ZoneRates {
    /// `num_reactions` of the network the arrays were sized for.
    pub num_reactions: usize,
    /// Packed values, `nz * stride` long.
    pub data: Vec<f64>,
}

impl ZoneRates {
    /// Values per zone (at least 1, so zone chunks are never empty).
    #[must_use]
    pub const fn stride(&self) -> usize {
        let s = 4 * self.num_reactions;
        if s == 0 {
            1
        } else {
            s
        }
    }

    /// Sizes the arrays for `nz` zones and `num_reactions` reactions,
    /// keeping the values of zones that remain; new entries are zero.
    pub fn ensure(&mut self, nz: usize, num_reactions: usize) {
        if self.num_reactions != num_reactions {
            self.num_reactions = num_reactions;
            self.data.clear();
        }
        let len = nz * self.stride();
        self.data.resize(len, 0.0);
    }

    /// Rate `i` (0-based net reaction index) of `kind` at 0-based zone `k`,
    /// or `None` when the arrays do not cover it.
    #[must_use]
    pub fn get(&self, kind: ZoneRateKind, i: usize, k: usize) -> Option<f64> {
        if i >= self.num_reactions {
            return None;
        }
        self.data
            .get(k * self.stride() + (kind as usize) * self.num_reactions + i)
            .copied()
    }
}

/// `save_rates` (`star/private/net.f90:790-811`) into the chunk of one zone.
pub fn save_rates_into(
    chunk: &mut [f64],
    num_reactions: usize,
    raw: &[f64],
    screened: &[f64],
    eps_nuc: &[f64],
    eps_neu: &[f64],
) {
    let nr = num_reactions;
    chunk[..nr].copy_from_slice(&raw[..nr]);
    chunk[nr..2 * nr].copy_from_slice(&screened[..nr]);
    chunk[2 * nr..3 * nr].copy_from_slice(&eps_nuc[..nr]);
    chunk[3 * nr..4 * nr].copy_from_slice(&eps_neu[..nr]);
}

#[cfg(test)]
mod tests {
    use super::{save_rates_into, ZoneRateKind, ZoneRates};

    #[test]
    fn saved_zone_rates_are_read_back_by_kind_reaction_and_zone() {
        let mut z = ZoneRates::default();
        z.ensure(2, 2);
        let stride = z.stride();
        save_rates_into(
            &mut z.data[stride..2 * stride],
            2,
            &[1.0, 2.0],
            &[3.0, 4.0],
            &[5.0, 6.0],
            &[7.0, 8.0],
        );
        assert_eq!(z.get(ZoneRateKind::Raw, 1, 1), Some(2.0));
        assert_eq!(z.get(ZoneRateKind::Screened, 0, 1), Some(3.0));
        assert_eq!(z.get(ZoneRateKind::EpsNuc, 1, 1), Some(6.0));
        assert_eq!(z.get(ZoneRateKind::EpsNeu, 0, 1), Some(7.0));
        assert_eq!(z.get(ZoneRateKind::Raw, 0, 0), Some(0.0));
        assert_eq!(z.get(ZoneRateKind::Raw, 2, 0), None);
        assert_eq!(z.get(ZoneRateKind::Raw, 0, 2), None);
    }
}
