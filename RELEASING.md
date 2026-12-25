# Releasing SPYRES

This runbook documents how `SPYRES` publishes binary wheels, source distributions (`sdist`), PyPI Trusted Publisher releases, and Zenodo-archived GitHub Releases (`#1737`).

## 1. One-Time Trusted Publisher & GitHub Environment Setup

Trusted Publishing uses GitHub OpenID Connect (`id-token: write`) with zero long-lived PyPI API tokens stored in repository secrets:

1. Create two protected GitHub Environments in `joshspeagle/SPYRES` Settings -> Environments:
   - `testpypi`: restricted to tags matching `v*` (optional deployment reviewer rule).
   - `pypi`: restricted to tags matching `v*`, requiring manual deployment reviewer approval before publishing to production PyPI.
2. On **TestPyPI** (`https://test.pypi.org/manage/account/publishing/`), register a pending Trusted Publisher:
   - PyPI project name: `spyres`
   - Owner: `joshspeagle`
   - Repository name: `SPYRES`
   - Workflow name: `release.yml`
   - Environment name: `testpypi`
3. On **PyPI** (`https://pypi.org/manage/account/publishing/`), register the identical pending Trusted Publisher with:
   - PyPI project name: `spyres`
   - Owner: `joshspeagle`
   - Repository name: `SPYRES`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
4. Verify the Zenodo GitHub webhook is active on `joshspeagle/SPYRES` so publishing a final GitHub Release triggers Zenodo archival automatically.

## 2. Pre-Tag Release Checklist

Before tagging `vX.Y.Z` (or `vX.Y.ZrcN`):

1. Confirm `pyproject.toml` (`[project].version`), `Cargo.toml` (`[workspace.package].version`), and `CHANGELOG.md` (`## [X.Y.Z]`) match the base release version `X.Y.Z` on `main`. Do not commit `-rc` / `rcN` version strings to `pyproject.toml` or `Cargo.toml`.
2. Confirm the target commit is reachable on `origin/main` (`git merge-base --is-ancestor <sha> origin/main`) and that the nightly verification campaign (`.github/workflows/campaign.yml`) completed green (`conclusion == "success"`) on that commit, or on an ancestor since which only tests, documentation, version numbers and dashboard records changed (`#2241`; `python scripts/ci/release_campaign_gate.py --repo joshspeagle/SPYRES --sha <sha>` checks this) (`Bijective Known-Gaps & Level-2 Module Hex Gates` green, zero undeclared gaps, zero undeclared skipped tests). The `gate` job in `.github/workflows/release.yml` enforces ancestry unconditionally on `push` tags and enforces the green campaign gate on final `v*` tags.
3. Confirm the dashboard coverage workflow (`.github/workflows/dashboard.yml`) completed green on that exact commit SHA with both Rust unit-only line coverage `>= 90%` and Python (`src/spyres`) line coverage `>= 90%` (`#345`).
4. Confirm `git status` is clean on `main` and no unmerged release-blocking pull requests remain open.

## 3. Release Workflow (`release.yml`) Stages

- **Dry-run (`workflow_dispatch`)**: Uses the base version in `pyproject.toml` and `Cargo.toml` on the dispatched ref, runs `gate`, `build-wheels` (`linux-x86_64`, `linux-aarch64`, `macos-arm64`, single `cp312-abi3` wheel per platform), `build-sdist` (including `crates/spyres-crlibm-sys/{csrc,config}` completeness checks), `test-wheel` (clean `cp312-abi3` wheel install + NumPy/Rust FFI smoke on Python `3.14` and `3.13`, plus full Python `3.12` `spyres data fetch`, `spyres data verify`, `tests/wheel/test_user_mesa_wheel.py`, and deterministic 5-step strict ZAMS trace), `test-sdist`, and `cross-platform-check` (`LOGS/history.data` with provenance headers masked and metadata-stripped `final.mod` `SHA-256` equality across all 3 platforms). Never publishes or creates a GitHub Release.
- **Release candidate (`vX.Y.ZrcN`)**: Tagged directly on `origin/main` while committed `pyproject.toml` and `Cargo.toml` remain at base version `X.Y.Z`; `build-wheels` and `build-sdist` rewrite ephemeral CI copies to `X.Y.ZrcN` (`pyproject.toml`) and `X.Y.Z-rc.N` (`Cargo.toml`) before running `maturin`. Runs all build, smoke, and cross-platform checks, then publishes to `testpypi` and runs `testpypi-smoke` across all 3 platforms. Skips `publish-pypi` and `github-release`.
- **Final release (`vX.Y.Z`)**: Enforces `origin/main` ancestry and the green `campaign.yml` gate (on the tagged commit or an ancestor that differs only as described in the checklist), runs all build/smoke/cross-platform checks against the matching `X.Y.Z` manifests, publishes and smoke-tests on `testpypi`, publishes to `pypi` (after manual environment approval), and creates the GitHub Release attaching wheels, `sdist`, `SHA256SUMS.txt`, and extracted `CHANGELOG.md` notes.

## 4. Tagging Procedure

1. Rehearse with a release candidate tag directly on `main`:
   - Confirm committed `pyproject.toml` and `Cargo.toml` on `main` both carry base version `0.1.0` (never commit `rc` versions), then create and push the signed tag on the target `main` commit:
     ```bash
     git tag -s v0.1.0rc1 -m "SPYRES v0.1.0rc1"
     git push origin v0.1.0rc1
     ```
   - Inspect `release.yml` execution (including temporary `0.1.0rc1` / `0.1.0-rc.1` manifest rewrites during build) through `testpypi-smoke` on all 3 platforms.
2. Promote to final `0.1.0`:
   - Confirm `pyproject.toml`, `Cargo.toml`, and `CHANGELOG.md` on `main` match `0.1.0`, and wait for the nightly `campaign.yml` run on that exact commit to finish green.
   - Create and push the signed tag on that green `main` commit:
     ```bash
     git tag -s v0.1.0 -m "SPYRES v0.1.0"
     git push origin v0.1.0
     ```
   - Approve the `pypi` environment deployment when prompted, monitor `.github/workflows/release.yml` through `github-release`, and confirm the Zenodo archive mints a release DOI and badge.

## 5. Immutability & Recovery Policy

PyPI and TestPyPI never allow overwriting or re-uploading an existing filename or version. If a regression or packaging defect is discovered after `publish-pypi` runs:

1. Yank the affected release on PyPI (`pip install spyres` ignores yanked releases whenever a non-yanked version satisfies the specifier, while exact `==` pins such as `pip install spyres==0.1.0` still install a yanked release).
2. Fix the defect on `main`, bump to the next patch version (`0.1.1`), update `CHANGELOG.md`, run the green `campaign.yml` verification, and tag `v0.1.1`.
