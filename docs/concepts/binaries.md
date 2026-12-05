# Binary Star Evolution

Tidal dissipation, gravitational radiation, magnetic braking, and Roche-lobe mass transfer tightly couple each star's structure to the two-body orbit. Evolving two stars concurrently requires resolving steep mass-transfer rates alongside orbital angular momentum sinks across every step.

!!! tip "In plain words"
    When a star expands beyond its Roche lobe, gas spills onto its companion or leaves the system. Mass exchange, winds, tides, and gravitational waves continually reshape the orbit and stellar spins.

## Keplerian orbit and Roche geometry

Component masses $M_1, M_2$, period $P_{\mathrm{orb}}$, separation $a$, and eccentricity $e$ fix orbital angular momentum $J_{\mathrm{orb}}$:

$$J_{\mathrm{orb}} = M_1 M_2 \sqrt{\frac{G a (1 - e^2)}{M_1 + M_2}}$$

Volume-equivalent Roche lobe radii $R_{\mathrm{RL}, j}$ follow Eggleton's smooth rational approximation across arbitrary mass ratios $q = M_j / M_{3-j}$.

## Roche-lobe overflow and mass transfer

Mass transfer turns on smoothly near $R_1 \approx R_{\mathrm{RL}, 1}$ and strengthens rapidly as stellar layers cross the inner Lagrangian nozzle $L_1$:

- **Optically thin overflow (Ritter):** Evaluates exponential atmospheric mass flux scaled by surface pressure scale height $H_P$.
- **Optically thick overflow (Kolb & Ritter):** Integrates sub-photospheric Bernoulli flow once the stellar radius exceeds $R_{\mathrm{RL}, 1}$.
- **Implicit RLOF solver:** Brackets and converges donor mass-loss rate $\dot{M}_{\mathrm{RLOF}}$ implicitly so the post-step donor radius matches its Roche lobe.
- **Contact systems and role switching:** Models outer-Lagrangian $L_2$ mass loss and Marchant contact envelopes (`binary/private/binary_mdot.f90:113-147`) and supports donor-accretor role switching.

## Compact accretors and black-hole spin

Point-mass companions enforce Eddington radiative capture limits and compute disk accretion luminosity (`binary/private/binary_mdot.f90:587-592`). For black-hole accretors, Bardeen thin-disk accretion evolves Kerr spin $a_*$ and radiative efficiency $\eta_{\mathrm{ISCO}}$ (`binary/private/binary_evolve.f90:151-159`).

![Ritter optically thin mass-transfer rates across Roche-lobe overflow and Kerr black-hole spin evolution.](../assets/figures/wave5_binary_rlof_evolution.png)

*Figure: Left panel shows Safe Rust Ritter (1988) mass-transfer rate $\log_{10}|\dot{M}_{\mathrm{RLOF}}|$ across Roche-lobe excess for a $2.0 + 1.4\,M_\odot$ binary. Right panel plots Kerr spin $a_*$ and efficiency $\eta_{\mathrm{ISCO}}$ versus accreted mass ratio from $M_{\mathrm{BH},0} = 6.0\,M_\odot$, $a_* = 0.15$. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` (`wave5.py`) on 2026-12-05.*

## Orbital angular momentum and tides

Orbital angular momentum updates across each step (`binary/private/binary_evolve.f90:321`) sum four physical torque and energy channels:

| Mechanism | Physical effect | Source module |
| :--- | :--- | :--- |
| Gravitational radiation | Peters quadrupole decay of $a$ and $e$ | `binary/private/binary_jdot.f90:95-111` |
| Magnetic braking | Rappaport convective-envelope spin-down torque | [`binary` API](../reference/api/binary.md) |
| Mass-loss carry-off | Specific angular momentum loss via donor wind and isotropic re-emission | `binary/private/binary_jdot.f90:136-199` |
| Tidal dissipation | Equilibrium and radiative damping torques plus tidal heating | `binary/private/binary_edot.f90:93` |

To configure binary runs and implicit transfer schemes, inspect the [`binary` API](../reference/api/binary.md) and [defaults reference](../reference/defaults.md).
