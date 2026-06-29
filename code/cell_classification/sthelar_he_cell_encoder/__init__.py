"""Utilities for training STHELAR H&E cell-composition encoders."""

__all__ = [
    "CELL_TYPES",
    "HGSOC_DERIVED_TYPES",
    "HGSOC_MARKER_PANELS",
    "STHELAR_FINE_CELL_TYPES",
    "STHELAR_FINE_TYPE_ID_TO_NAME",
]

CELL_TYPES = ["Epithelial", "Melanocyte", "Immune", "Stromal", "Other"]

from .hgsoc_fine_types import HGSOC_DERIVED_TYPES, HGSOC_MARKER_PANELS
from .sthelar_fine_labels import STHELAR_FINE_CELL_TYPES, STHELAR_FINE_TYPE_ID_TO_NAME
