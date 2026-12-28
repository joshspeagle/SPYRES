//! Products of a step that several components read (`#2220`): the mixing
//! coefficient and its type on every face, convective boundaries as
//! continuous mass coordinates, and the energy a split burn released.
//!
//! Transport and burn write them at the end of every try
//! ([`crate::transport::Transport::write_products`],
//! [`crate::burn::BurnCoupling::write_products`]); hooks see them in
//! [`crate::extras::StepView`] and drivers through
//! [`crate::Engine::products`]. Every list is empty until a component
//! writes it, so a recipe that writes none pays nothing.

/// What drives the mixing across a face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixingType {
    /// No mixing.
    #[default]
    None,
    /// Convection (mixing-length theory or a replacement).
    Convection,
    /// Overshoot beyond a convective boundary.
    Overshoot,
    /// Semiconvection.
    Semiconvection,
    /// Thermohaline mixing.
    Thermohaline,
    /// Rotationally induced mixing.
    Rotation,
    /// Any other process, named by the component that writes it.
    Other,
}

/// Which side of a convective region a boundary bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryKind {
    /// The bottom (inner edge) of a convective region.
    Bottom,
    /// The top (outer edge) of a convective region.
    Top,
}

/// A convective boundary at a continuous mass coordinate, located inside
/// a cell rather than snapped to a face, so a boundary that moves by less
/// than a cell per step is followed continuously.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectiveBoundary {
    /// Mass coordinate of the boundary, from the centre (g).
    pub m: f64,
    /// Which edge of the region.
    pub kind: BoundaryKind,
}

/// The shared products of the last try.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepProducts {
    /// Mixing diffusion coefficient on each face (cm^2 s^-1); face `k` is
    /// the outer face of cell `k`. Empty or of length `n_zones`.
    pub d_mix: Vec<f64>,
    /// What drives the mixing on each face. Empty or of length `n_zones`.
    pub mix_type: Vec<MixingType>,
    /// Convective boundaries, from the surface inward.
    pub boundaries: Vec<ConvectiveBoundary>,
    /// Specific energy released by the split burn over the try, per cell
    /// (erg g^-1). Empty or of length `n_zones`.
    pub eps_split_burn: Vec<f64>,
    /// Heating from element diffusion over the try, per cell
    /// (erg g^-1 s^-1): the specific energy at the cell's density and
    /// temperature before the diffusion call less that after it, over the
    /// step (MESA's `eps_diffusion`). Empty when not formed.
    pub eps_diffusion: Vec<f64>,
    /// White-dwarf sedimentation heating from element diffusion over the
    /// try, per cell (erg g^-1 s^-1; MESA's `eps_WD_sedimentation`). Empty
    /// when off.
    pub eps_wd_sedimentation: Vec<f64>,
    /// The energy equation's source from phase separation on
    /// crystallisation over the try, per cell (erg g^-1 s^-1). Empty when
    /// off or when nothing separated.
    pub eps_phase_separation: Vec<f64>,
    /// The try's no-mixing mask per face (MESA's mixing type codes: `-1`
    /// crystallized, `10` phase separation's mixed region, `0` free);
    /// empty when off.
    pub no_mixing_faces: Vec<i8>,
    /// Where each cell's material came from, when a mass-change stage of
    /// the try reported it ([`crate::mesh::Mesh::take_mass_map`]).
    pub mass_map: Option<crate::mesh::MassMap>,
}

impl StepProducts {
    /// Empties every list, keeping the allocations.
    pub fn clear(&mut self) {
        self.d_mix.clear();
        self.mix_type.clear();
        self.boundaries.clear();
        self.eps_split_burn.clear();
        self.eps_diffusion.clear();
        self.eps_wd_sedimentation.clear();
        self.eps_phase_separation.clear();
        self.no_mixing_faces.clear();
        self.mass_map = None;
    }

    /// Checks that every per-face and per-cell list is empty or has one
    /// entry per zone.
    ///
    /// # Errors
    ///
    /// Names the first list of another length.
    pub fn validate(&self, n_zones: usize) -> Result<(), String> {
        for (name, len) in [
            ("d_mix", self.d_mix.len()),
            ("mix_type", self.mix_type.len()),
            ("eps_split_burn", self.eps_split_burn.len()),
            ("eps_diffusion", self.eps_diffusion.len()),
            ("eps_wd_sedimentation", self.eps_wd_sedimentation.len()),
            ("eps_phase_separation", self.eps_phase_separation.len()),
            ("no_mixing_faces", self.no_mixing_faces.len()),
        ] {
            if len != 0 && len != n_zones {
                return Err(format!(
                    "{name} has {len} entries for {n_zones} zones"
                ));
            }
        }
        Ok(())
    }
}
