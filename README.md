# LSCC-Habitat-Radiomics

## Overview

This repository provides the executable implementation of a habitat-based multiparametric MRI radiomics framework for predicting pathological cervical lymph node metastasis (LNM) in patients with laryngeal squamous cell carcinoma (LSCC).

The framework is implemented as a Streamlit-based research application using four frozen prediction models:

- Habitat-fusion (HF) radiomics model
- Whole-tumor (WT) radiomics model
- Clinical model
- Radiomics–clinical combined model

The source code, feature-extraction settings, fitted model files, and preprocessing pipelines are provided to facilitate independent evaluation and reproducibility of the final prediction workflow.

## Repository Structure

```text
LSCC-Habitat-Radiomics/
├── app.py
├── lscc_all_models_predictor.py
├── requirements.txt
├── start_streamlit.bat
├── models/
│   ├── habitat_model.pkl
│   ├── HF_model.pkl
│   ├── WT_model.pkl
│   ├── clinical_model.pkl
│   └── combined_model.pkl
└── resources/
    └── LSCC_LNM_User_Manual.md
```

## Installation

Download or clone this repository:

```bash
git clone https://github.com/coldcao2026/LSCC-Habitat-Radiomics.git
cd LSCC-Habitat-Radiomics
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

Windows users can alternatively launch the application using `start_streamlit.bat`.

## Required Inputs

The application requires four NIfTI files:

- T2-weighted MRI (T2WI)
- Contrast-enhanced T1-weighted MRI (T1C)
- Diffusion-weighted MRI (DWI)
- Primary-tumor segmentation mask

T1C, DWI, and the tumor mask must be preregistered to the T2WI reference space. Images should be provided before N4 bias-field correction and isotropic resampling.

The following clinical variables are additionally required for the clinical and combined models:

- Type of laryngeal cancer
- Clinical T stage
- MRI-reported lymph node status
- Pathological differentiation

## Automated Prediction Workflow

The application automatically performs:

1. Input validation and quality control
2. N4 bias-field correction
3. Isotropic resampling to 1 × 1 × 1 mm³
4. Voxel-level feature generation
5. Habitat assignment using the frozen clustering model
6. Radiomic feature extraction
7. Feature preprocessing and model inference
8. Prediction probability output

Automated MRI registration and tumor segmentation are not included in the current implementation.

## Model Availability and Reproducibility

The fitted model files in the `models/` directory contain the frozen models and associated preprocessing objects. The retained radiomic features, fitted logistic regression coefficients, and intercepts can be accessed from the corresponding model objects.

No model retraining, feature selection, or parameter optimization is performed during inference.

Detailed instructions are available in the user manual located in the `resources/` directory.

## Data Availability

Patient-level MRI and clinical data are not publicly available because of patient privacy and institutional regulations. De-identified data may be made available upon reasonable request and subject to institutional and ethical approval.

## Disclaimer

This software is intended for research and academic evaluation only. It is not a standalone clinical diagnostic device and should not replace professional clinical judgment.

## Contact

Department of Otolaryngology–Head and Neck Surgery

The First Affiliated Hospital, Zhejiang University School of Medicine

Hangzhou, China
