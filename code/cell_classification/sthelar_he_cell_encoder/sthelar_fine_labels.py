from __future__ import annotations

"""Official STHELAR fine cell categories.

The `cat2idx.json` file in STHELAR stores zero-based category indices, while the
NPZ `type_map` uses one-based label IDs. Keep both views explicit to avoid the
classic off-by-one gremlin.
"""

STHELAR_FINE_CELL_TYPES = [
    "T_NK",
    "B_Plasma",
    "Myeloid",
    "Blood_vessel",
    "Fibroblast_Myofibroblast",
    "Epithelial",
    "Specialized",
    "Melanocyte",
    "Dead",
]

STHELAR_FINE_NAME_TO_TYPE_ID = {name: idx + 1 for idx, name in enumerate(STHELAR_FINE_CELL_TYPES)}
STHELAR_FINE_TYPE_ID_TO_NAME = {idx + 1: name for idx, name in enumerate(STHELAR_FINE_CELL_TYPES)}

STHELAR_FINE_TO_COARSE = {
    "T_NK": "Immune",
    "B_Plasma": "Immune",
    "Myeloid": "Immune",
    "Blood_vessel": "Stromal",
    "Fibroblast_Myofibroblast": "Stromal",
    "Epithelial": "Epithelial",
    "Specialized": "Other",
    "Melanocyte": "Melanocyte",
    "Dead": "Other",
}

STHELAR_COARSE5_CELL_TYPES = [
    "Immune",
    "Stroma_vessel",
    "Epithelial",
    "Melanocyte",
    "Other_dead",
]

STHELAR_FINE_TO_COARSE5 = {
    "T_NK": "Immune",
    "B_Plasma": "Immune",
    "Myeloid": "Immune",
    "Blood_vessel": "Stroma_vessel",
    "Fibroblast_Myofibroblast": "Stroma_vessel",
    "Epithelial": "Epithelial",
    "Specialized": "Other_dead",
    "Melanocyte": "Melanocyte",
    "Dead": "Other_dead",
}


def aggregate_fine_probabilities_to_coarse5(
    probabilities: dict[str, float],
    *,
    output_prefix: str = "coarse5_",
) -> dict[str, float]:
    """Aggregate STHELAR cell9 probabilities into the stable coarse5 scheme."""
    coarse = {f"{output_prefix}{cell_type}": 0.0 for cell_type in STHELAR_COARSE5_CELL_TYPES}
    for fine_type, value in probabilities.items():
        coarse_type = STHELAR_FINE_TO_COARSE5.get(fine_type)
        if coarse_type is None:
            continue
        coarse[f"{output_prefix}{coarse_type}"] += float(value)
    total = sum(coarse.values())
    if total > 0:
        coarse = {key: value / total for key, value in coarse.items()}
    return coarse
