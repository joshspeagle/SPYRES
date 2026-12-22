# SPDX-License-Identifier: GPL-3.0-or-later
"""Public ``BinaryExtras`` base class for coupled binary Python hooks.

Each method corresponds to one user-facing MESA ``26.4.1`` ``binary`` hook
row in ``benchmarks/migration_map/hooks.toml`` (33 methods covering 37 rows,
including the two ``star:`` aliases for ``extra_binary_history_columns``) plus
the live ``other_wind_msun_yr`` callback (34 methods total).

Aligned with the frozen ``BinaryExtras`` Rust trait (``#1833``,
``c197de63c``) and ``spyres-config/1`` intake (``#1827``, ``ca227656d``).
Runtime wiring in ``spyres run`` follows in ``#1828``.
"""

from __future__ import annotations

from spyres.extras.types import (
    BinaryAction,
    ControlUpdates,
    FieldReadable,
    HistoryColumn,
)


class BinaryExtras:
    """Base class for user-defined Python coupled-binary extras callbacks.

    Read binary state via ``binary_system.get(name)`` on the read-only
    :class:`~spyres.extras.types.FieldReadable` view (`b%` fields). Return
    explicit action directives or update dictionaries rather than mutating
    fields in place.
    """

    def extras_binary_controls(
        self, binary_system: FieldReadable
    ) -> ControlUpdates:
        """Apply binary control setup before evolution begins.

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            Optional mapping of control updates, or ``None``.
        """
        del binary_system
        return None

    def extras_binary_startup(
        self, binary_system: FieldReadable, restart: bool
    ) -> BinaryAction:
        """Run once before the coupled binary evolution loop.

        Args:
            binary_system: Read-only binary system field view.
            restart: ``True`` when starting from a restart photo.

        Returns:
            Action directive, or ``None`` to keep going.
        """
        del binary_system, restart
        return None

    def extras_binary_start_step(
        self, binary_system: FieldReadable
    ) -> BinaryAction:
        """Run at the start of each coupled binary step attempt.

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            Action directive, or ``None`` to keep going.
        """
        del binary_system
        return None

    def check_model(self, binary_system: FieldReadable) -> BinaryAction:
        """Inspect a converged coupled binary trial step before acceptance.

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            Action directive, or ``None`` to keep going.
        """
        del binary_system
        return None

    def finish_step(self, binary_system: FieldReadable) -> BinaryAction:
        """Inspect an accepted coupled binary step.

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            Action directive, or ``None`` to keep going.
        """
        del binary_system
        return None

    def extras_binary_after_evolve(self, binary_system: FieldReadable) -> None:
        """Run once after coupled binary evolution terminates.

        Args:
            binary_system: Read-only binary system field view.
        """
        del binary_system

    def extra_binary_history_columns(
        self, binary_system: FieldReadable
    ) -> list[HistoryColumn]:
        """Return custom scalar columns for ``binary_history.data``.

        Combines MESA ``how_many_extra_binary_history_columns`` and
        ``data_for_extra_binary_history_columns`` (and their ``star:`` aliases).

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            List of ``(column_name, value)`` pairs.
        """
        del binary_system
        return []

    def extra_binary_history_header_items(
        self, binary_system: FieldReadable
    ) -> list[HistoryColumn]:
        """Return custom header items for ``binary_history.data``.

        Combines MESA ``how_many_extra_binary_history_header_items`` and
        ``data_for_extra_binary_history_header_items``.

        Args:
            binary_system: Read-only binary system field view.

        Returns:
            List of ``(header_name, value)`` pairs.
        """
        del binary_system
        return []

    def other_wind_msun_yr(
        self,
        star: FieldReadable,
        star_idx: int,
        ignore_rlof_flag: bool,
        l1: float,
        m1: float,
        r1: float,
        t1: float,
    ) -> float | None:
        """Return custom component wind mass-loss rate in a binary.

        Matches the live ``PyBinaryExtrasAdapter::other_wind_msun_yr`` call
        signature (``star_idx`` is ``1`` or ``2``).

        Args:
            star: Read-only component star field view.
            star_idx: Component index (``1`` or ``2``).
            ignore_rlof_flag: ``True`` if RLOF is ignored on this call.
            l1: Surface luminosity [Lsun].
            m1: Component mass [Msun].
            r1: Surface radius [Rsun].
            t1: Surface effective temperature [K].

        Returns:
            Signed wind rate [Msun yr^-1] (negative for mass loss), or ``None``.
        """
        del star, star_idx, ignore_rlof_flag, l1, m1, r1, t1
        return None

    def other_accreted_material_j(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Override specific angular momentum of accreted material."""
        del binary_system
        return None

    def other_adjust_mdots(self, binary_system: FieldReadable) -> object | None:
        """Override donor and accretor mass-transfer rates [g s^-1]."""
        del binary_system
        return None

    def other_binary_photo_read(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Restore custom state from a binary restart photo."""
        del binary_system
        return None

    def other_binary_photo_write(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Serialize custom state into a binary restart photo."""
        del binary_system
        return None

    def other_binary_wind_transfer(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Override wind mass-transfer accretion fractions."""
        del binary_system
        return None

    def other_ce_binary_evolve_step(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Advance one step of custom common-envelope evolution."""
        del binary_system
        return None

    def other_ce_binary_finish_step(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Finalize one step of custom common-envelope evolution."""
        del binary_system
        return None

    def other_ce_init(self, binary_system: FieldReadable) -> object | None:
        """Initialize custom common-envelope evolution."""
        del binary_system
        return None

    def other_ce_rlo_mdot(self, binary_system: FieldReadable) -> object | None:
        """Override RLOF mass-transfer rate during common envelope [g s^-1]."""
        del binary_system
        return None

    def other_check_implicit_rlo(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Check convergence of custom implicit RLOF iteration."""
        del binary_system
        return None

    def other_edot_enhance(self, binary_system: FieldReadable) -> object | None:
        """Override eccentricity-rate enhancement factor."""
        del binary_system
        return None

    def other_edot_tidal(self, binary_system: FieldReadable) -> object | None:
        """Override tidal eccentricity rate ``edot_tidal`` [s^-1]."""
        del binary_system
        return None

    def other_extra_edot(self, binary_system: FieldReadable) -> object | None:
        """Supply additional orbital eccentricity rate ``extra_edot`` [s^-1]."""
        del binary_system
        return None

    def other_extra_jdot(self, binary_system: FieldReadable) -> object | None:
        """Supply additional orbital angular-momentum torque [erg]."""
        del binary_system
        return None

    def other_implicit_function_to_solve(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Supply residual for custom implicit binary root finding."""
        del binary_system
        return None

    def other_jdot_gr(self, binary_system: FieldReadable) -> object | None:
        """Override gravitational-radiation orbital torque [erg]."""
        del binary_system
        return None

    def other_jdot_ls(self, binary_system: FieldReadable) -> object | None:
        """Override spin-orbit coupling torque [erg]."""
        del binary_system
        return None

    def other_jdot_mb(self, binary_system: FieldReadable) -> object | None:
        """Override magnetic-braking torque [erg]."""
        del binary_system
        return None

    def other_jdot_missing_wind(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Override angular-momentum loss from non-accreted wind [erg]."""
        del binary_system
        return None

    def other_jdot_ml(self, binary_system: FieldReadable) -> object | None:
        """Override angular-momentum loss from isotropic mass loss [erg]."""
        del binary_system
        return None

    def other_mdot_edd(self, binary_system: FieldReadable) -> object | None:
        """Override Eddington accretion limit ``mdot_edd`` [g s^-1]."""
        del binary_system
        return None

    def other_rlo_mdot(self, binary_system: FieldReadable) -> object | None:
        """Override Roche-lobe overflow mass-transfer rate [g s^-1]."""
        del binary_system
        return None

    def other_sync_spin_to_orbit(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Override tidal spin-orbit synchronization step (partial)."""
        del binary_system
        return None

    def other_tidal_deformation_switch_function(
        self, binary_system: FieldReadable
    ) -> object | None:
        """Override tidal deformation switch fraction in ``[0, 1]``."""
        del binary_system
        return None

    def other_tsync(self, binary_system: FieldReadable) -> object | None:
        """Override tidal synchronization timescale [s] (partial)."""
        del binary_system
        return None
