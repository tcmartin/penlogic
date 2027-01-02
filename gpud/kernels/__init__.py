"""Importing this package registers every kernel with gpud.registry.KERNELS."""
from . import linalg, grids, typed, games, text, symops  # noqa: F401
