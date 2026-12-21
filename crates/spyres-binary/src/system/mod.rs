// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem` state container, initialization, RLOF, and
//! angular-momentum drivers.

pub mod checkpoint;
pub mod edot;
pub mod field_accessor;
pub mod init;
pub mod jdot;
pub mod mutators;
pub mod photo_mesa;
pub mod photo_mesa_build;
pub mod photos;
pub mod rlof;
pub mod snapshot;
pub mod star_attempt;
#[allow(clippy::module_inception)]
pub mod system;
pub mod tides;
pub mod twins;
pub mod wind;
