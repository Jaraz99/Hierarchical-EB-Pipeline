# Hierarchical EB Pipeline

Repository accompanying the article:

> A Hierarchical Deep Learning Pipeline for Photometric Analysis of Eclipsing Contact Binaries with Uncertainty-Aware Parameter Estimation

---

# Overview

This repository contains the complete software, datasets, pretrained models, inference workflows, Bayesian optimization routines, and observational analysis tools used in the associated scientific article concerning hierarchical deep learning analysis of contact eclipsing binaries.

The repository implements a hierarchical machine learning framework for the photometric analysis of W UMa systems using synthetic and observational TESS light curves. The pipeline combines:

- synthetic light-curve generation with PHOEBE
- spot classification
- spot localization
- ensemble regression
- uncertainty-aware parameter estimation
- Bayesian optimization refinement
- PHOEBE-based light-curve reconstruction

The repository was organized to ensure computational reproducibility of the experiments, figures, tables, and results presented in the manuscript.

---

# Repository Structure

```text
hierarchical_eb_pipeline/
│
├── hierarchical_pipeline/
│   ├── trained_models/
│   ├── synthetic_datasets/
│   ├── notebooks/
│   ├── bayesian_optimization/
│   ├── preprocessing/
│   └── retraining/
│
├── phoebe-scripts/
│
├── tess-samples/
│
├── requirements.txt
└── README.md
```

---

# Hierarchical Pipeline

Directory:

```text
hierarchical_pipeline/
```

This directory contains the complete machine learning framework used throughout the article, including pretrained models, compressed datasets, preprocessing workflows, training notebooks, inference routines, and Bayesian optimization modules.

---

# Trained Models

Directory:

```text
hierarchical_pipeline/trained_models/
```

---

## Stage 1: Spot Detection

```text
stage1_spot_detection/
└── model_spot_valid.h5
```

This model performs binary classification to determine whether a stellar spot configuration is required for a given eclipsing binary light curve.

### Output Classes

- Spot present
- Spot absent

---

## Stage 2: Spot Localization

```text
stage2_spot_localization/
└── model_spot_side.h5
```

This model determines the host stellar component containing the detected stellar spot.

### Output Classes

- Primary component
- Secondary component

---

## Regression Ensemble

```text
regression_ensemble/
├── model_ens_0.h5
├── model_ens_1.h5
├── model_ens_2.h5
├── model_ens_3.h5
├── model_ens_4.h5
└── std_X_reg.npy
```

This directory contains the ensemble regression models used for physical parameter inference.

The final prediction corresponds to the averaged output of the five ensemble members. This ensemble strategy improves prediction robustness and uncertainty calibration.

The file `std_X_reg.npy` contains the normalization statistics required during inference.

---

# Synthetic Datasets

Directory:

```text
hierarchical_pipeline/synthetic_datasets/
```

This directory contains the compressed synthetic datasets used during model training, validation, and testing.

The datasets were distributed in compressed NumPy `.npz` format in order to:

- reduce repository storage requirements
- preserve numerical precision
- simplify data portability
- allow full dataset inclusion within repository limitations

Compressed datasets provide efficient storage while maintaining compatibility with standard NumPy scientific workflows.

Dataset partitions include:

- training datasets (`train_*.npz`)
- validation datasets (`val_*.npz`)
- testing datasets (`test_*.npz`)

### Example Files

```text
train_w0_00000.npz
val_w12_00004.npz
test_w21_00003.npz
```

---

## Dataset Contents

Each compressed dataset contains:

- normalized phase-folded synthetic light curves
- physical model parameters
- uncertainty estimates
- classification labels

The synthetic data were generated using PHOEBE forward models spanning a broad range of contact binary physical configurations.

---

# Synthetic Dataset File Formats

The repository includes metadata files describing the synthetic datasets and PHOEBE forward models.

---

## ids-todos.dat

Single-column file containing the UUID associated with each synthetic light curve.

### Format

```text
UUID
```

---

## molestia-todos.dat

CSV file containing nuisance parameters used during PHOEBE forward modeling.

### Columns

| Column | Description |
|---|---|
| `model_id` | Light curve UUID |
| `porb` | Orbital period (days) |
| `teff_primary` | Effective temperature of primary star (Kelvin) |
| `ntriangles` | Number of PHOEBE mesh triangles |

---

## parametros-todos.dat

CSV file containing the main physical parameters used during synthetic generation.

### Columns

| Column | Description |
|---|---|
| `model_id` | Light curve UUID |
| `q` | Component mass ratio (`M2/M1`) |
| `fillout_factor` | System fillout factor |
| `incl` | Orbital inclination (degrees) |
| `teffratio` | Effective temperature ratio (`T2/T1`) |
| `l3` | Third-light flux contribution |
| `spot_component` | Host stellar component for spot |
| `spot_long` | Spot longitude (degrees) |
| `spot_relteff` | Relative spot temperature scaling |
| `spot_radius` | Angular spot diameter (degrees) |

Empty spot-related entries indicate spot-free configurations.

---

## muestras-ruido-{#}.dat

Pseudo-CSV files containing normalized phase-folded synthetic light curves with synthetic observational noise.

Each sample contains:

- model UUID
- orbital phase
- normalized flux
- flux uncertainty

### Format

```text
Model UUID
phase,norm_flux,flux_sigma
```

Each light curve contains 101 phase samples.

---

# Notebook Documentation

This section describes the principal notebooks included in the repository, their scientific purpose, required inputs, generated outputs, and relationship to the associated manuscript.

The notebooks constitute the main computational workflows used throughout the synthetic data generation, model training, inference, Bayesian refinement, and observational validation stages of the hierarchical pipeline.

---

# Synthetic Dataset Generation Notebooks

Directory:

```text
phoebe-scripts/
```

---

## generador-muestras-contacto.ipynb

### Purpose

Generation of synthetic contact eclipsing binary light curves using PHOEBE forward models.

### Inputs

- orbital parameter grids
- stellar configurations
- spot configurations
- nuisance parameters

### Outputs

- synthetic light curves
- PHOEBE forward models
- parameter metadata tables
- UUID-linked samples

### Relationship to Manuscript

This notebook was used to construct the synthetic datasets employed throughout the hierarchical deep learning training pipeline.

---

## add-noise-samples.ipynb

### Purpose

Injection of synthetic observational noise into generated PHOEBE light curves.

### Inputs

- synthetic noiseless light curves
- observational uncertainty models

### Outputs

- noisy synthetic light curves
- uncertainty estimates

### Relationship to Manuscript

Used to simulate realistic observational conditions during neural network training and validation.

---

## phase-bin-lc.ipynb

### Purpose

Phase binning and normalization of synthetic light curves.

### Inputs

- raw PHOEBE-generated light curves

### Outputs

- normalized phase-folded samples

### Relationship to Manuscript

Used during preprocessing prior to neural network training.

---

## dividir-muestras.ipynb

### Purpose

Partitioning of synthetic datasets into training, validation, and testing subsets.

### Inputs

- generated synthetic samples

### Outputs

- training datasets
- validation datasets
- test datasets

### Relationship to Manuscript

Used to create the datasets employed during all machine learning experiments.

---

## validate-physical-params.ipynb

### Purpose

Validation of the physical consistency of generated synthetic systems.

### Inputs

- PHOEBE model parameters
- generated samples

### Outputs

- parameter validation diagnostics
- rejected invalid configurations

### Relationship to Manuscript

Ensured that the generated synthetic systems remained physically plausible.

---

## graficar-muestras.ipynb

### Purpose

Visualization and inspection of generated synthetic light curves.

### Inputs

- synthetic datasets

### Outputs

- light-curve visualizations
- diagnostic plots

### Relationship to Manuscript

Used for quality inspection and visualization of generated datasets.

---

# Hierarchical Pipeline Notebooks

Directory:

```text
hierarchical_pipeline/notebooks/
```

---

## stage1_spot_detection.ipynb

### Purpose

Training of the binary classifier responsible for determining whether a stellar spot configuration is required.

### Inputs

- synthetic phase-folded light curves
- spot/no-spot labels

### Outputs

- trained classifier weights
- classification metrics
- confusion matrices

### Relationship to Manuscript

Implements the first stage of the hierarchical classification pipeline described in the article.

---

## stage2_spot_localization.ipynb

### Purpose

Training of the classifier used to identify the stellar component containing the spot.

### Inputs

- spot-positive light curves
- component labels

### Outputs

- trained localization model
- classification metrics

### Relationship to Manuscript

Implements the second hierarchical classification stage used during spot localization.

---

## stage3_parameter_regression.ipynb

### Purpose

Training of the ensemble regression models used for physical parameter inference.

### Inputs

- synthetic light curves
- physical model parameters

### Outputs

- ensemble regression models
- uncertainty estimates
- regression diagnostics

### Relationship to Manuscript

Implements the uncertainty-aware regression framework described in the article.

---

## hierarchical_pipeline_inference.ipynb

### Purpose

Main notebook implementing the complete hierarchical inference pipeline.

### Inputs

- observed or synthetic light curves
- pretrained classification models
- pretrained regression ensemble

### Outputs

- inferred physical parameters
- uncertainty estimates
- spot classifications
- reconstructed PHOEBE models

### Relationship to Manuscript

This notebook reproduces the primary inference workflow presented throughout the article.

---

## retraining_module.ipynb

### Purpose

Incremental retraining of the hierarchical pipeline using observational samples.

### Inputs

- observational light curves
- inferred parameter corrections

### Outputs

- updated model weights
- retraining diagnostics

### Relationship to Manuscript

Implements the retraining strategy discussed in the manuscript.

---

## dataset_chunk_generation.ipynb

### Purpose

Generation of compressed dataset chunks for efficient large-scale training.

### Inputs

- synthetic datasets

### Outputs

- compressed `.npz` dataset partitions

### Relationship to Manuscript

Used to organize large-scale training datasets into portable compressed files.

---

# Bayesian Optimization Notebooks

Directory:

```text
hierarchical_pipeline/bayesian_optimization/
```

---

## bayesian_optimization_pipeline.ipynb

### Purpose

Bayesian optimization of neural network hyperparameters.

### Inputs

- hyperparameter search spaces
- training datasets
- evaluation metrics

### Outputs

- optimized hyperparameter configurations
- optimization history
- convergence diagnostics

### Relationship to Manuscript

Used to optimize the hierarchical regression and classification models.

---

## corner_plot.ipynb

### Purpose

Visualization of Bayesian optimization parameter correlations.

### Inputs

- optimization trial results

### Outputs

- corner plots
- posterior parameter visualizations

### Relationship to Manuscript

Used to generate the Bayesian optimization visualizations presented in the article.

---

# Solved Systems Analysis

Directory:

```text
applications/solved_systems/
```

---

## solved_systems_parameter_extraction.ipynb

### Purpose

Inference and reconstruction of observationally solved eclipsing binary systems.

### Inputs

- TESS light curves
- pretrained models
- PHOEBE bundles

### Outputs

- inferred parameters
- PHOEBE reconstructions
- comparison figures
- chi-square evaluations

### Relationship to Manuscript

Used to generate the solved-system analyses and comparisons presented in the observational validation section.

---

# Unsolved Systems Analysis

Directory:

```text
applications/unsolved_systems/
```

---

## unsolved_systems_analysis.ipynb

### Purpose

Inference and reconstruction of previously unsolved W UMa systems.

### Inputs

- TESS observational light curves
- pretrained inference models

### Outputs

- inferred system parameters
- reconstructed light curves
- spot classifications
- chi-square evaluations

### Relationship to Manuscript

Used during the large-scale observational analysis of unsolved systems discussed in the article.

---

# TESS Processing Notebooks

Directory:

```text
tess-samples/
```

---

## get-samples.ipynb

### Purpose

Retrieval and downloading of TESS light curves from observational archives.

### Outputs

- raw TESS light curves

### Relationship to Manuscript

Used to construct the observational validation sample.

---

## phase-correct-samples.ipynb

### Purpose

Correction of phase alignment such that eclipses occur at consistent orbital phases.

### Outputs

- phase-corrected light curves

### Relationship to Manuscript

Used during preprocessing of observational TESS systems.

---

## phoebe-test-samples.ipynb

### Purpose

Comparison of inferred solutions with PHOEBE reconstructions.

### Outputs

- reconstructed light curves
- comparison diagnostics

### Relationship to Manuscript

Used to validate the physical consistency of inferred solutions.

---

# Software Dependencies

Main dependencies include:

- Python
- TensorFlow / Keras
- NumPy
- SciPy
- Pandas
- Matplotlib
- AstroPy
- PHOEBE
- scikit-learn
- Lightkurve
- scienceplots

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

# Relationship to the Associated Article

This repository contains all software and datasets required to reproduce the experiments presented in the associated manuscript, including:

- synthetic dataset generation
- hierarchical model training
- spot classification
- uncertainty-aware regression
- Bayesian optimization refinement
- PHOEBE reconstruction
- solved-system analyses
- TESS observational validation

The repository includes pretrained neural networks and compressed synthetic datasets to facilitate reproducibility without requiring regeneration of the complete training datasets.

---

# Reproducibility Notes

The synthetic datasets were distributed in compressed NumPy `.npz` format to reduce storage requirements while preserving full numerical precision and reproducibility.

The repository includes:

- pretrained models
- compressed datasets
- observational samples
- preprocessing workflows
- inference pipelines
- reconstruction notebooks

This enables direct reproduction of the principal results presented in the associated manuscript.

---

# Citation

If this repository contributes to your research, please cite:

1. The associated scientific article
2. The Zenodo repository DOI
3. PHOEBE
4. TESS/MAST observational products

---

# Acknowledgments

This repository makes use of:

- PHOEBE
- NASA TESS mission data
- MAST archive services
- TensorFlow/Keras
- AstroPy ecosystem
