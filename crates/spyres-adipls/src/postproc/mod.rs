// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 ADIPLS mode post-processing routines
//! (`#171`, Package A2b):
//!
//! - [`kiner`] / [`kiner_with_observer`]
//!   (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`)
//! - [`varfrq`] / [`varfrq_with_observer`]
//!   (`adipls/adipack.c/adipls/varfrq.n.d.f:1-427`)
//! - [`setobs_st`] (`adipls/adipack.c/adipls/setobs_st.c.d.f:1-150`)
//! - [`setssm`] (`adipls/adipack.c/adipls/setssm.n.d.f:1-59`)
//! - [`sigout`] and [`DefaultSigoutHandler`]
//!   (`adipls/adipack.c/adipls/sigout.c.d.f:1-418`,
//!   `adipls/adipack.c/gensr/ofiles.c.f:205-232, 317-353`)

mod kiner;
mod sigout;
mod summary;
mod varfrq;

pub use kiner::{kiner, kiner_with_observer, kiner_with_state, KinerOutput};
pub use sigout::{sigout, DefaultSigoutHandler, HandlerSaved, SigoutState};
pub use summary::{
    setobs_st, setssm, CrotSplit, ObsStState, RotkerRecord, SetssmOutput,
    SetssmState, SsmModelRecord, Ssummm,
};
pub use varfrq::{varfrq, varfrq_with_observer, Varcon, VarfrqCache};
