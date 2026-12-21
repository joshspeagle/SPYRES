// SPDX-License-Identifier: GPL-3.0-or-later
//! On a binary retry, each star with `restore_mesh_on_retry` restores the
//! model stored before the remesh, and its `prepare_to_retry` runs
//! `normalize_dqs` on the restored `prev_mesh_dq`
//! (`star/private/evolve.f90:2191-2208`;
//! `binary/private/run_binary_support.f90:612`).
//!
//! The expected `dq` is upstream's `normalize_dqs`
//! (`star/private/star_utils.f90:669-709`) evaluated in the test on the
//! donor's `dq` at the start of the step, with one `dq` scaled by `1 + 1e-8`
//! so that `normalize_dqs` changes every cell. The orbit is wide, so no mass
//! leaves the donor and the step does not change `dq` otherwise.

#![forbid(unsafe_code)]
use crate::common;
use spyres_binary::{
    BinaryExtras, BinaryExtrasAction, BinarySystem, DefaultBinaryExtras,
};
use spyres_const::SECYER;

/// Asks for one outer retry of model `step_target`.
struct RetryOnce {
    step_target: usize,
    did_retry: bool,
}

impl BinaryExtras for RetryOnce {
    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if bin.donor.model_number == self.step_target && !self.did_retry {
            self.did_retry = true;
            BinaryExtrasAction::Retry
        } else {
            BinaryExtrasAction::KeepGoing
        }
    }
}

/// Upstream `normalize_dqs` (`star_utils.f90:669-709`) on `dq` (`len = nz`).
fn upstream_normalize_dqs(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    let mut midq = 0;
    for k in 1..nz {
        if dq[k] > dq[midq] {
            midq = k;
        }
    }
    let mut dqsum1 = 0.0_f64;
    for &d in &dq[..=midq] {
        dqsum1 += d;
    }
    let mut dqsum2 = 0.0_f64;
    for k in (midq + 1..nz).rev() {
        dqsum2 += dq[k];
    }
    dq.iter().map(|&d| d / (dqsum1 + dqsum2)).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn binary_retry_with_restore_mesh_on_retry_normalizes_restored_donor_dq() {
    let mut sys = common::build_rlof_binary_with(2.0, 1.5, 100.0);
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mesh_delta_coeff = 0.2;
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
    }).unwrap();
    let (dt2, _) = sys
        .try_step_with_extras(5.0e2 * SECYER, &mut DefaultBinaryExtras)
        .expect("binary step 1");
    let nz = sys.donor.nz;
    let k = nz / 2;
    sys.donor.dq[k] *= 1.0 + 1.0e-8;
    let dq_start = sys.donor.dq[..nz].to_vec();

    let mut extras = RetryOnce {
        step_target: 2,
        did_retry: false,
    };
    sys.try_step_with_extras(dt2, &mut extras)
        .expect("binary step 2 across an outer retry");
    assert!(extras.did_retry);
    assert_eq!(sys.donor.nz, nz, "the retry restores the pre-remesh mesh");
    assert_eq!(
        bits(&sys.donor.dq[..nz]),
        bits(&upstream_normalize_dqs(&dq_start))
    );
}
