"""Normalize the RMSD return value across superpose3d releases."""

import numpy as np


def rmsd_scalar(value):
    """Return a scalar RMSD from a number or a one-element array."""
    return float(np.asarray(value).item())
