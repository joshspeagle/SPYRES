# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point of ``python -m spyres.lab.capture``."""

from __future__ import annotations

import sys

from spyres.lab.capture.cli import main

sys.exit(main())
