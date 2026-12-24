# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point: ``python -m spyres.lab.profile``."""

from __future__ import annotations

import sys

from spyres.lab.profile.cli import main

sys.exit(main())
