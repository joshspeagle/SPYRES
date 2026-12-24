// SPDX-License-Identifier: GPL-3.0-or-later
//! Cell and face profiles of a toy state: the microphysics and convection
//! quantities that the split operators, the mesh planner and the history
//! writer read.
//!
//! Face `k` is the outer face of cell `k`; face values for `k >= 1`
//! interpolate linearly in mass between cells `k - 1` and `k`, exactly as
//! in the structure equations ([`crate::physics`]). Entries at face 0 (the
//! photosphere) are zero.

use std::marker::PhantomData;

use spyres_next_engine::error::{EngineError, MicroError};
use spyres_next_engine::state::State;
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::eos::{eos, LN_RHO_RANGE, LN_T_RANGE};
use crate::mlt::{mlt, Convection, FaceIn};
use crate::network::{eps_nuc, molar, rates};
use crate::opacity::kap;
use crate::physics::face_masses;
use crate::species::{inv_mu, metals, H1, N_SPECIES};

/// Profiles of one state. Cell vectors and face vectors have length
/// `n_zones`.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceProfile<P: MathPolicy> {
    /// ln(P / dyn cm^-2) per cell.
    pub ln_p: Vec<f64>,
    /// Specific internal energy (erg g^-1) per cell.
    pub e: Vec<f64>,
    /// `1 / mu` per cell (dimensionless).
    pub inv_mu: Vec<f64>,
    /// Opacity (cm^2 g^-1) per cell.
    pub kap: Vec<f64>,
    /// Nuclear energy generation (erg g^-1 s^-1) per cell.
    pub eps_nuc: Vec<f64>,
    /// Mass inside each face (g).
    pub m_face: Vec<f64>,
    /// Density at each face (g cm^-3).
    pub rho_face: Vec<f64>,
    /// Radiative gradient at each face (dimensionless).
    pub grad_rad: Vec<f64>,
    /// Adiabatic gradient at each face (dimensionless).
    pub grad_ad: Vec<f64>,
    /// Convective discriminant `grad_rad - grad_L` at each face
    /// ([`crate::mlt`]).
    pub y_conv: Vec<f64>,
    /// Mixing diffusion coefficient at each face (cm^2 s^-1).
    pub d_mix: Vec<f64>,
    _policy: PhantomData<P>,
}

impl<P: MathPolicy> FaceProfile<P> {
    /// Computes the profiles of `state` with convection settings `conv`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Micro`] when a cell lies outside the toy EOS
    /// domain.
    pub fn of(state: &State, conv: Convection) -> Result<Self, EngineError> {
        let nz = state.n_zones();
        let mut p = Self {
            ln_p: vec![0.0; nz],
            e: vec![0.0; nz],
            inv_mu: vec![0.0; nz],
            kap: vec![0.0; nz],
            eps_nuc: vec![0.0; nz],
            m_face: face_masses(&state.dm),
            rho_face: vec![0.0; nz],
            grad_rad: vec![0.0; nz],
            grad_ad: vec![0.0; nz],
            y_conv: vec![0.0; nz],
            d_mix: vec![0.0; nz],
            _policy: PhantomData,
        };
        let mut cp = vec![0.0; nz];
        let mut gad = vec![0.0; nz];
        let mut delta = vec![0.0; nz];
        for k in 0..nz {
            let (lr, lt) = (state.ln_rho[k], state.ln_t[k]);
            let ok = lr.is_finite()
                && lt.is_finite()
                && (LN_RHO_RANGE.0..=LN_RHO_RANGE.1).contains(&lr)
                && (LN_T_RANGE.0..=LN_T_RANGE.1).contains(&lt);
            if !ok {
                return Err(MicroError::OutOfDomain {
                    provider: "toy-profile",
                    zone: k,
                }
                .into());
            }
            let mut x = [0.0; N_SPECIES];
            for (s, xs) in x.iter_mut().enumerate() {
                *xs = state.x.get(s, k);
            }
            p.inv_mu[k] = inv_mu(&x);
            let s = eos(Plain::<P>::new(lr), Plain::new(lt), p.inv_mu[k]);
            p.ln_p[k] = s.ln_p.val();
            p.e[k] = s.e.val();
            cp[k] = s.cp.val();
            gad[k] = s.grad_ad.val();
            delta[k] = s.delta.val();
            p.kap[k] =
                kap(Plain::<P>::new(lr), Plain::new(lt), x[H1], metals(&x))
                    .val();
            let y = molar(&state.x, k).map(Plain::<P>::new);
            p.eps_nuc[k] =
                eps_nuc(&rates(Plain::<P>::new(lr), Plain::new(lt), &y)).val();
        }
        for k in 1..nz {
            let (dmo, dmi) = (state.dm[k - 1], state.dm[k]);
            let (wo, wi) = (dmi / (dmo + dmi), dmo / (dmo + dmi));
            let mix = |a: f64, b: f64| wo * a + wi * b;
            let pf = mix(P::exp(p.ln_p[k - 1]), P::exp(p.ln_p[k]));
            p.rho_face[k] = P::exp(mix(state.ln_rho[k - 1], state.ln_rho[k]));
            let delta_face = mix(delta[k - 1], delta[k]);
            let face = FaceIn {
                t: Plain::<P>::new(P::exp(mix(
                    state.ln_t[k - 1],
                    state.ln_t[k],
                ))),
                rho: Plain::new(p.rho_face[k]),
                p: Plain::new(pf),
                kap: Plain::new(mix(p.kap[k - 1], p.kap[k])),
                cp: Plain::new(mix(cp[k - 1], cp[k])),
                grad_ad: Plain::new(mix(gad[k - 1], gad[k])),
                delta: Plain::new(delta_face),
                b_ledoux: conv.b_term(
                    -P::ln(p.inv_mu[k - 1]),
                    -P::ln(p.inv_mu[k]),
                    Plain::<P>::new(p.ln_p[k - 1]),
                    Plain::new(p.ln_p[k]),
                    Plain::new(delta_face),
                ),
                m: p.m_face[k],
                r: Plain::new(P::exp(state.ln_r[k])),
                lum: Plain::new(state.lum[k]),
            };
            let out = mlt(&face, conv.alpha);
            p.grad_rad[k] = out.grad_rad.val();
            p.grad_ad[k] = mix(gad[k - 1], gad[k]);
            p.y_conv[k] = out.y_conv.val();
            p.d_mix[k] = out.d_mix.val();
        }
        Ok(p)
    }

    /// Mass of the central convective region (g): the mass inside the
    /// outermost face of the run of convective faces that starts at the
    /// centre, with the boundary placed where the convective
    /// discriminant, interpolated linearly in mass between the last
    /// convective and the first radiative face, crosses zero. Zero when the
    /// innermost face is radiative.
    #[must_use]
    pub fn conv_core_mass(&self) -> f64 {
        let nz = self.y_conv.len();
        if nz < 2 || self.y_conv[nz - 1] <= 0.0 {
            return 0.0;
        }
        let mut k = nz - 1;
        while k > 1 && self.y_conv[k - 1] > 0.0 {
            k -= 1;
        }
        if k == 1 {
            return self.m_face[1];
        }
        // Face k convective, face k - 1 radiative.
        let (y_in, y_out) = (self.y_conv[k], self.y_conv[k - 1]);
        let (m_in, m_out) = (self.m_face[k], self.m_face[k - 1]);
        m_in + (m_out - m_in) * y_in / (y_in - y_out)
    }

    /// Nuclear luminosity `sum_k eps_nuc,k dm_k` (erg s^-1).
    #[must_use]
    pub fn l_nuc(&self, dm: &[f64]) -> f64 {
        self.eps_nuc.iter().zip(dm).map(|(e, m)| e * m).sum()
    }
}
