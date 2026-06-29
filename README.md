# Primary lesion spatial niche encoding lymph node metastasis tendency in invasive lobular carcinoma: a clinically deployable H&E-based virtual spatial transcriptome framework

This repository contains reproducible analysis code for the study **Primary lesion spatial niche encoding lymph node metastasis tendency in invasive lobular carcinoma: a clinically deployable H&E-based virtual spatial transcriptome framework**.

The code converts H&E whole-slide images into cell-level spatial tables, constructs virtual spatial microenvironment features, mines lymph-node metastasis-associated spatial niches, validates selected niches against public spatial transcriptomics data, and evaluates slide-level metastasis prediction features.

## Code Layout

### `code/cell_segmentation/`

Patch extraction and cell-instance segmentation utilities. These scripts tile WSI files, estimate tissue-containing patches, run Cellpose on patch images, perform optional stain normalization, and export QC summaries for segmentation parameter checks.

### `code/cell_classification/`

Cell9 inference and post-processing utilities. These scripts classify segmented cells into the Cell9 categories, apply the `P(Dead) > 0.85` gate used in the paper, renormalize non-Dead cell probabilities, and summarize filtered Cell9 tables. The `base_classifier/` and `sthelar_he_cell_encoder/` subfolders contain the inference-time model definition, image transforms, and label mappings needed to run a user-provided checkpoint.

### `code/marker_mining_core/`

Spatial niche construction and marker mining. These scripts build adaptive microenvironment graphs, enumerate cell-composition subspaces, mine KDTree marker intervals, and score marker enrichment at slide level.

### `code/marker_visualization/`

Visualization utilities for representative niche markers. These scripts render marker-hit matrices, three-column marker panels, PNAS reproduced marker panels, and transcriptomic support plots from user-supplied analysis outputs.

### `code/pnas_spot_validation/`

PNAS spatial transcriptomics validation utilities. These scripts align H&E-derived marker hits with CARD/Visium spot-level cell-type compositions and gene-expression signatures, then summarize whether selected H&E-derived niches are supported by spot-level transcriptomic measurements.

### `code/feature_table_generation/`

Slide-level feature construction utilities. These scripts aggregate global Cell9 proportions, spatial marker burdens, tumor-aware marker features, and strict region-level niche features into tables suitable for statistical analysis or downstream prediction models.

### `code/ablation/`

Feature ablation utilities. These scripts compare cell composition features, spatial niche features, and combined representations for lymph-node metastasis prediction.

### `code/prediction/`

Slide-level prediction utilities. The included `final_binary_prediction_model.py` contains the final binary prediction model
used to combine cell-composition and spatial-niche features. It expects user-provided input feature tables and does not include model weights or private data.

### `code/utilities/`

Shared WSI IO helpers used by preprocessing and visualization scripts.

## Dependencies

Core Python dependencies:

```bash
pip install numpy pandas scipy scikit-learn matplotlib pillow tqdm opencv-python
```

Optional dependencies depend on the task and file format:

```bash
pip install cellpose torch torchvision openslide-python tifffile
```

KFB support requires a local KFB reader installation.

## Usage

Each script exposes command-line arguments and expects the user to provide local paths to WSI files, patch/mask folders, Cell9 checkpoints, metadata tables, or analysis outputs. Model checkpoints and private data are not distributed with this code release.
