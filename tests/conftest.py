"""Shared test fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when tests are run from a clean clone.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
