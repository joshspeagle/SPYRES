//! Numerical differentiation (`dfridr`) and adaptive quadrature (`integrate`).
//!
//! Re-exports the verbatim MESA `26.4.1` Safe Rust ports from
//! [`num_lib_port`](crate::num_lib_port): Ridders' Neville-tableau polynomial
//! extrapolation derivative ([`dfridr`], `num/public/num_dfridr.dek`) and
//! adaptive Simpson 3/8 quadrature ([`integrate`], [`integrator`], [`simp38`],
//! `num/private/mod_integrate.f90` and `num/public/num_lib.f90`).

pub use crate::num_lib_port::{
    dfridr, integrate, integrator, simp38, Integrand,
};
