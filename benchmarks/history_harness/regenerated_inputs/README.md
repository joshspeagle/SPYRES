# Regenerated test inputs

Upstream test cases that ship a saved model (`standard_*.mod`) run only their
final stage from it when `MESA_SKIP_OPTIONAL` is set, which is upstream's
default test path. When MESA `26.4.1` itself cannot complete that stage from
the shipped model, the harness starts the stage from a model that MESA
`26.4.1` regenerated from the case's own unmodified inlists instead, and the
case's reference is MESA `26.4.1`'s run of that stage (`#866`).

Each replacement is declared in the case's `[[cases.regenerated_inputs]]`
table in `../case_manifest.toml`: the case file it replaces, the committed
model, the model's SHA-256 and the issue recording why. The harness copies the
upstream case directory, puts the model in place of the shipped file, and
fails if the model is missing or its SHA-256 differs
(`src/spyres/testing/harness/regenerated_inputs.py`). Nothing else about the case
changes.

| Case | Replaced file | Model | Issue |
| :--- | :--- | :--- | :--- |
| `star/make_pre_ccsn_13bvn` | `standard_after_si_burn.mod` | [`star/make_pre_ccsn_13bvn/after_si_burn.mod`](star/make_pre_ccsn_13bvn/README.md) | `#866` |

These are MESA outputs, not SPYRES outputs. Each case directory has a
`README.md` with the run that produced the model and a `PROVENANCE.json`.
