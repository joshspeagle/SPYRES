// SPDX-License-Identifier: GPL-3.0-or-later
//! Mode summary records (`setobs_st.c.d.f`, `setssm.n.d.f`).

use spyres_math::f_sqrt_mesa;

use crate::error::AdiplsError;
use crate::output::{Csummm, ObsSt};

/// Record `write(idsrkr) cs, nn, (x(n), rotker(n), n=1,nn)` of `rotker`
/// (`rotker.c.d.f`).
#[derive(Debug, Clone, PartialEq)]
pub struct RotkerRecord {
    /// Grand summary `cs(1:50)` with `cs(36) = beta`.
    pub cs: [f64; 50],
    /// Number of points `nn`.
    pub nn: usize,
    /// Mesh `x(1:nn)`.
    pub x: Vec<f64>,
    /// Rotational kernel.
    pub kernel: Vec<f64>,
}

/// Rotational splitting quantities matching `common/crot_split/`
/// (`adipls/adipack.c/adipls/setobs_st.c.d.f:54`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CrotSplit {
    /// Ledoux factor $\beta$.
    pub beta: f64,
    /// Splitting coefficients `split(1:4)`.
    pub split: [f64; 4],
}

/// Accumulation state for `common/cobs_param/` across modes of one ADIPLS
/// call (`adipls/adipack.c/adipls/setobs_st.c.d.f:64-105`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ObsStState {
    /// Mode observation flag `icobs_st = icobs_st0 + 10 * icobs_st1`.
    pub icobs_st: i32,
    /// Frequency source selector `icobs_st0` (`1`, `4`, `5`, `6`, ...).
    pub icobs_st0: i32,
    /// Rotational splitting selector `icobs_st1` (`0`, `1`, `11`).
    pub icobs_st1: i32,
    /// Accumulated `obs_st(1:10, 1:nobs_st)` records.
    pub records: Vec<ObsSt>,
}

impl ObsStState {
    /// Clear accumulated observations and flag (`nobs_st = 0`).
    pub fn clear(&mut self) {
        self.icobs_st = 0;
        self.icobs_st0 = 0;
        self.icobs_st1 = 0;
        self.records.clear();
    }
}

/// Append one [`ObsSt`] record from grand summary `csummm(1:50)` into
/// `state`, matching `setobs_st` (`adipls/adipack.c/adipls/setobs_st.c.d.f:1-150`).
///
/// # Errors
/// Returns [`AdiplsError::InvalidCsummmIndex`] on summary access failure.
/// When `state.records.len() >= nobs_stmx` the mode is not stored and the
/// last stored record is returned, as upstream leaves `nobs_st` unchanged
/// (`setobs_st.c.d.f:109-121`); with no stored record that read is out of
/// bounds and returns [`AdiplsError::Solver`].
#[allow(clippy::too_many_arguments)]
pub fn setobs_st(
    csummm: &Csummm,
    iriche: i32,
    iper: i32,
    ispcpr: i32,
    irotkr: i32,
    nobs_stmx: usize,
    perfac: f64,
    crot_split: &CrotSplit,
    state: &mut ObsStState,
) -> Result<ObsSt, AdiplsError> {
    if state.records.is_empty() {
        let ic0 = if ispcpr == 0 || ispcpr == 5 {
            if iriche == 1 {
                5
            } else if iper == 1 {
                1
            } else {
                6
            }
        } else if ispcpr == 1 {
            if iper == 1 {
                1
            } else {
                6
            }
        } else {
            ispcpr
        };

        let ic1 = if irotkr == 11 {
            1
        } else if irotkr == 21 {
            11
        } else {
            0
        };
        state.icobs_st0 = ic0;
        state.icobs_st1 = ic1;
        state.icobs_st = ic0 + 10 * ic1;
    }

    if state.records.len() >= nobs_stmx {
        // `setobs_st.c.d.f:109-121`: upstream prints an error and returns
        // without storing the mode; `nobs_st` still points at the last stored
        // record, which the caller then reads (`spcout_adi`).
        return state.records.last().copied().ok_or_else(|| {
            AdiplsError::Solver {
                routine: "setobs_st",
                message: "nobs_stmx = 0: obs_st(., nobs_st = 0) is read out \
                          of bounds (setobs_st.c.d.f:109-121, #169)"
                    .to_string(),
            }
        });
    }

    let mut obs = [0.0_f64; 10];
    obs[0] = csummm.get_f64(18)?;
    obs[1] = csummm.get_f64(19)?;
    obs[3] = csummm.get_f64(24)?;
    obs[2] = if state.icobs_st0 == 5 {
        1000.0_f64 * csummm.get_f64(37)?
    } else if state.icobs_st0 == 1 {
        1000.0_f64 * csummm.get_f64(27)?
    } else if state.icobs_st0 == 6 {
        f_sqrt_mesa(csummm.get_f64(21)?) / (60.0e-6_f64 * perfac)
    } else {
        f_sqrt_mesa(csummm.get_f64(20)?) / (60.0e-6_f64 * perfac)
    };

    if irotkr == 11 {
        obs[4] = crot_split.beta;
        obs[5] = crot_split.split[0];
    }
    if irotkr == 21 {
        obs[4] = crot_split.beta;
        obs[5] = crot_split.split[0];
        obs[6] = crot_split.split[1];
        obs[7] = crot_split.split[2];
    }

    let rec = ObsSt::from_array(obs);
    state.records.push(rec);
    Ok(rec)
}

/// Seven-word short summary record `ssummm(1:7)` matching `setssm`
/// (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ssummm {
    /// Real short-summary fields `ssummm(1:5)`: `[el, iord, sig, ekin, frq_mHz]`.
    pub ss: [f64; 5],
    /// Equivalenced integer fields `issumm(1:2) = [icase, iorign]`.
    pub iss: [i32; 2],
}

/// Word 7 of the records `ssummm` and `ssmmod` that `sigout` writes to
/// `idsssm` (`sigout.c.d.f:365-366`; both arrays are `dimension (7)` locals
/// of `sigout`, `sigout.c.d.f:19`). `setssm` sets words 1 to 6 only
/// (`setssm.n.d.f:26-56`), so upstream writes an unset stack word there:
/// `ssmmod(7)` holds a stack address and `ssummm(7)` changes from run to
/// run (measured in `benchmarks/fortran_mesa/adipls_ssm_word7`). The project
/// lead chose to write `0`, and the artifact comparison masks these two
/// words (`#171`, Deferred bug #1654).
const SSM_WORD7: u64 = 0;

impl Ssummm {
    /// The 7 words `sigout` writes for `ssummm` (`sigout.c.d.f:366`): `ss(1:5)`,
    /// `issumm(1:2)` in word 6 by `equivalence (ssummm(6),issumm(1))`
    /// (`sigout.c.d.f:67`, little-endian), and word 7 (`SSM_WORD7`).
    #[must_use]
    pub fn record_words(&self) -> [u64; 7] {
        let mut w = [0_u64; 7];
        for (wi, v) in w.iter_mut().zip(self.ss) {
            *wi = v.to_bits();
        }
        // `as` reinterprets the two's-complement bits of each `integer`.
        #[allow(clippy::cast_sign_loss)]
        let (lo, hi) = (self.iss[0] as u32, self.iss[1] as u32);
        w[5] = u64::from(lo) | (u64::from(hi) << 32);
        w[6] = SSM_WORD7;
        w
    }
}

impl SsmModelRecord {
    /// The 7 words `sigout` writes for `ssmmod` (`sigout.c.d.f:365`):
    /// `ssmod(1:6)` from `setssm` and word 7 (`SSM_WORD7`).
    #[must_use]
    pub fn record_words(&self) -> [u64; 7] {
        let d = self.data_1_to_4;
        [
            self.header_minus_one.to_bits(),
            self.xmod.to_bits(),
            d[0].to_bits(),
            d[1].to_bits(),
            d[2].to_bits(),
            d[3].to_bits(),
            SSM_WORD7,
        ]
    }
}

/// Short-summary model header record `ssmod(1:6)` emitted when `irmod == 1`
/// (`adipls/adipack.c/adipls/setssm.n.d.f:50-56`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsmModelRecord {
    /// Sentinel `-1.0` (`ssmod(1)`).
    pub header_minus_one: f64,
    /// Model index `xmod` (`ssmod(2) = cs(1)`).
    pub xmod: f64,
    /// First four AMDL header scalars `data(1:4)` (`ssmod(3:6) = cs(2:5)`).
    pub data_1_to_4: [f64; 4],
}

/// Combined output of one [`setssm`] call
/// (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetssmOutput {
    /// Short summary record `ssummm`.
    pub ssummm: Ssummm,
    /// Model change flag `irmod`.
    pub irmod: i32,
    /// Model header record when `irmod == 1`.
    pub model_record: Option<SsmModelRecord>,
}

/// Persistent model-change tracker for [`setssm`]
/// (`csmodp(2:5)` in `adipls/adipack.c/adipls/setssm.n.d.f:21-24`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetssmState {
    csmodp: [f64; 4],
}

impl Default for SetssmState {
    fn default() -> Self {
        Self {
            csmodp: [-1.0_f64; 4],
        }
    }
}

/// Convert grand summary `csummm(1:50)` into short summary `ssummm` and emit
/// an optional model record when model header scalars `cs(2:5)` change,
/// matching `setssm` (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`).
///
/// # Errors
/// Returns [`AdiplsError::InvalidCsummmIndex`] on summary access failure.
pub fn setssm(
    csummm: &Csummm,
    state: &mut SetssmState,
) -> Result<SetssmOutput, AdiplsError> {
    let mut ss = [0.0_f64; 5];
    ss[0] = csummm.get_f64(18)?;
    ss[1] = csummm.get_f64(19)?;
    ss[2] = csummm.get_f64(21)?;
    if ss[2] <= 0.0_f64 {
        ss[2] = csummm.get_f64(20)?;
    }
    ss[3] = csummm.get_f64(24)?;
    ss[4] = csummm.get_f64(27)?;
    if ss[4] <= 0.0_f64 {
        ss[4] = 16.666_666_667_f64 / csummm.get_f64(25)?;
    }
    let ics = csummm.icsumm();
    let iss = [ics[4], ics[5]];

    let sp_1e5 = f64::from(1.0e-5_f32);
    let mut irmod = 0_i32;
    for (i, &cs_prev) in state.csmodp.iter().enumerate() {
        let csi = csummm.get_f64(i + 2)?;
        if csi != 0.0_f64 && (cs_prev / csi - 1.0_f64).abs() > sp_1e5 {
            irmod = 1;
        }
    }

    let model_record = if irmod == 1 {
        let mut data_1_to_4 = [0.0_f64; 4];
        for i in 0..4 {
            let csi = csummm.get_f64(i + 2)?;
            state.csmodp[i] = csi;
            data_1_to_4[i] = csi;
        }
        Some(SsmModelRecord {
            header_minus_one: -1.0_f64,
            xmod: csummm.get_f64(1)?,
            data_1_to_4,
        })
    } else {
        None
    };

    Ok(SetssmOutput {
        ssummm: Ssummm { ss, iss },
        irmod,
        model_record,
    })
}
