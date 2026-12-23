// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `mix/predictive_mix.rs` (`#[cfg(test)] #[path]`).

use super::*;
use crate::controls::{StarControls, StarJobControls};
use crate::hydro::vars::set_hydro_vars;
use crate::init::zams::load_zams_model;

/// The trial in `eval_mixing_coeffs` must end as upstream's does
/// (`star/private/predictive_mix.f90:813-852`): the cell state is put back
/// and the opacities and face MLT values are recomputed, the latter with
/// `do1_mlt_2` default arguments. A non-default `alpha_mlt` used by the
/// trial and a stale `gradT` on entry must both be replaced by the
/// default-argument recomputation.
#[test]
fn test_eval_mixing_coeffs_recomputes_kap_and_default_mlt_on_reset() {
    let ctrl = StarControls {
        initial_mass: 4.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    let nz = model.nz;
    let sp = model.species;
    let k_top_mz = nz - 40;
    let k_bot_mz = nz - 30;
    let (k_a, k_b) = (k_top_mz + 1, k_bot_mz);

    // Trial composition: the cell at the bottom of the window, applied to
    // every cell of the window.
    let xa_mx = model.xa[k_bot_mz * sp..(k_bot_mz + 1) * sp].to_vec();
    // Non-default per-face alpha read only by the trial call, and a
    // stale `gradT` that a copy-back reset would keep.
    let alpha_trial = 2.5 * model.controls.mixing_length_alpha;
    model.aux.mixing.alpha_mlt.fill(alpha_trial);
    for k in k_a..=k_b {
        model.gradt[k] = -1.0;
    }

    // Expected state: what upstream's restore loops compute on the
    // untouched model.
    let mut expected = model.clone();
    eval_kap_for_range(&mut expected, k_top_mz, k_bot_mz)
        .expect("expected kap");
    for k in k_a..=k_b {
        do1_mlt_2(&mut expected, k, None, None).expect("expected mlt");
    }

    let xa_before = model.xa.clone();
    let lnd_before = model.lnd.clone();
    let mut d = vec![0.0; nz];
    let mut vc = vec![0.0; nz];
    let mut grada = vec![0.0; nz];
    let mut gradr = vec![0.0; nz];
    let (ka, kb) = eval_mixing_coeffs(
        &mut model, k_bot_mz, k_top_mz, &xa_mx, &mut d, &mut vc, &mut grada,
        &mut gradr,
    )
    .expect("eval_mixing_coeffs");
    assert_eq!((ka, kb), (k_a, k_b));

    assert_eq!(model.xa, xa_before);
    assert_eq!(model.lnd, lnd_before);
    for k in k_top_mz..=k_bot_mz {
        assert_eq!(
            model.opacity[k].to_bits(),
            expected.opacity[k].to_bits(),
            "opacity at cell {k}"
        );
    }
    let mx = &model.aux.mixing;
    let ex = &expected.aux.mixing;
    for k in k_a..=k_b {
        assert_ne!(model.gradt[k], -1.0, "stale gradT kept at face {k}");
        for (name, got, want) in [
            ("gradT", model.gradt[k], expected.gradt[k]),
            ("gradr", model.gradr[k], expected.gradr[k]),
            ("gradL", model.gradl[k], expected.gradl[k]),
            ("mlt_D", model.mlt_d[k], expected.mlt_d[k]),
            ("mlt_vc", model.mlt_vc[k], expected.mlt_vc[k]),
            ("mlt_cdc", model.mlt_cdc[k], expected.mlt_cdc[k]),
            ("mlt_Gamma", model.mlt_gamma[k], expected.mlt_gamma[k]),
            (
                "mlt_mixing_length",
                mx.mlt_mixing_length[k],
                ex.mlt_mixing_length[k],
            ),
            ("grada_face", mx.grada_face[k], ex.grada_face[k]),
            ("L_conv", mx.l_conv[k], ex.l_conv[k]),
        ] {
            assert_eq!(got.to_bits(), want.to_bits(), "{name} at face {k}");
        }
        assert_eq!(mx.mlt_mixing_type[k], ex.mlt_mixing_type[k]);
        // The reset uses `mixing_length_alpha`, not the trial alpha.
        let lambda_default =
            model.controls.mixing_length_alpha * model.scale_height[k];
        assert_eq!(
            mx.mlt_mixing_length[k].to_bits(),
            lambda_default.to_bits(),
            "mixing length at face {k}"
        );
    }
}

#[test]
fn test_add_predictive_mixing_runs_check_loop_when_no_boundaries_or_disabled() {
    let mut m_no_bdy = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m_no_bdy.d_mix = vec![0.0, 1.0, f64::NAN, 0.0];
    assert!(
        add_predictive_mixing(&mut m_no_bdy).is_err(),
        "non-finite d_mix with empty conv_bdy_loc must trigger check_loop error"
    );

    let mut m_disabled = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m_disabled.aux.mixing.conv_bdy_loc = vec![2];
    m_disabled.aux.mixing.conv_bdy_q = vec![0.5];
    m_disabled.aux.mixing.top_conv_bdy = vec![true];
    m_disabled.d_mix = vec![0.0, f64::INFINITY, 1.0, 0.0];
    assert!(
        add_predictive_mixing(&mut m_disabled).is_err(),
        "non-finite d_mix with all predictive_mix flags false must trigger check_loop error"
    );
}

#[test]
fn test_eval_ingest_limit_k0_and_interior_face() {
    let mut m = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.t = vec![1.0e6, 2.0e6, 4.0e6];
    m.dq = vec![0.25, 0.25, 0.5];
    m.lum = vec![1.0e33, 2.0e33, 3.0e33];
    m.dt = 100.0;
    let grada = [0.4, 0.4, 0.4];
    let gradr = [0.8, 1.0, 1.0];

    let lim0 = eval_ingest_limit(&m, &grada, &gradr, 0.5, 0);
    let want0 = 0.5 * (AMU * 1.0e33 / (BOLTZM * 1.0e6)) * (1.0 - 0.5) * 100.0;
    assert_eq!(lim0.to_bits(), want0.to_bits());

    let lim1 = eval_ingest_limit(&m, &grada, &gradr, 0.5, 1);
    let t_face1 = 0.5 * 2.0e6 + 0.5 * 1.0e6;
    let want1 = 0.5 * (AMU * 2.0e33 / (BOLTZM * t_face1)) * (1.0 - 0.4) * 100.0;
    assert_eq!(lim1.to_bits(), want1.to_bits());
}
