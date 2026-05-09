"""Lightweight type aliases shared across the backend (mypy --strict friendly)."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArr = NDArray[np.floating[Any]]
"""Generic float ndarray (any precision). Used for equity curves, observations."""

IntArr = NDArray[np.integer[Any]]
"""Generic int ndarray. Used for action sequences."""
