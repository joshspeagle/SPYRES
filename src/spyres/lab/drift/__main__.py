# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point for ``python -m spyres.lab.drift``."""

from __future__ import annotations

import sys

from spyres.lab.drift.cli import main

if __name__ == "__main__":
    sys.exit(main())
