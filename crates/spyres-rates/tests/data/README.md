# Test data fixtures

- `reactions.list`: copy of `data/rates_data/reactions.list` from MESA release
  26.4.1 (git tag `26.4.1`), 392 lines, SHA-256
  `3d906f219e836b1631436cd329bfb1d72fb0670f84ae5a48a64929b1d76348c9`. It is
  the input of `read_reaction_parameters`
  (`rates/private/rates_initialize.f90`) and is not part of the MESA test-input
  bundle. It is used only by `tests/reaction_parameters.rs`.
- `reaclib_handles_light_nuclei.txt`, `hdf5_min/`: see the tests that read them.
