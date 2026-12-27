// SPDX-License-Identifier: GPL-3.0-or-later
//! Species named by predictive mixing sets are looked up in the run's
//! network, once it is known (`#2225`): the same name gives a different
//! index in another network, and a name outside the network is an error.

use spyres_next_star::overshoot::{BdyLoc, ZoneType};
use spyres_next_star::predictive::{
    NamedSpecies, PredZoneLoc, Predictive, PredictiveSet, SpeciesRole,
};
use spyres_next_star::species::Species;

fn named(avoid: &str, ingest: &str) -> Predictive {
    Predictive {
        sets: vec![
            PredictiveSet::new(ZoneType::Any, PredZoneLoc::Core, BdyLoc::Any),
            PredictiveSet::new(ZoneType::Any, PredZoneLoc::Surf, BdyLoc::Any),
        ],
        by_name: vec![
            NamedSpecies {
                set: 0,
                name: avoid.into(),
                role: SpeciesRole::AvoidReversal,
            },
            NamedSpecies {
                set: 1,
                name: ingest.into(),
                role: SpeciesRole::LimitIngestion(0.4),
            },
        ],
    }
}

#[test]
fn predictive_species_take_their_index_in_the_runs_network() {
    for net in ["basic.net", "pp_cno_extras_o18_ne22.net"] {
        let sp = Species::of_net_name(net).expect(net);
        let p = named("he4", "h1").resolve(sp.names()).unwrap();
        assert_eq!(p.sets[0].avoid_reversal, Some(sp.he4), "{net}");
        assert_eq!(p.sets[0].limit_ingestion, None, "{net}");
        assert_eq!(p.sets[1].limit_ingestion, Some((sp.h1, 0.4)), "{net}");
        assert_eq!(p.by_name, Vec::new());
    }
    // The case that went wrong: he4 is 2 in basic.net and 3 after h2.
    let basic = Species::of_net_name("basic.net").unwrap();
    let pp = Species::of_net_name("pp_cno_extras_o18_ne22.net").unwrap();
    assert_eq!((basic.he4, pp.he4), (2, 3));
}

#[test]
fn a_predictive_species_outside_the_network_is_an_error() {
    let sp = Species::of_net_name("basic.net").unwrap();
    let e = named("fe56", "h1").resolve(sp.names()).unwrap_err();
    assert!(e.contains("'fe56' is not in the network"), "{e}");
    let e = named("he4", "ne22").resolve(sp.names()).unwrap_err();
    assert!(e.contains("set 2") && e.contains("'ne22'"), "{e}");
}
