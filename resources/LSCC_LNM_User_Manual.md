# LSCC Cervical Lymph Node Metastasis Prediction Tool
## User Manual

### 1. Purpose
This research tool estimates the probability of pathological cervical lymph node metastasis (LNM) in laryngeal squamous cell carcinoma (LSCC) using four frozen prediction models:
- HF radiomics model
- WT radiomics model
- Clinical model
- Combined radiomics–clinical model

This tool is intended for research use only and is not a standalone diagnostic device.

### 2. Required MRI files
Upload four NIfTI files:
- `T2.nii.gz`
- `T1C.nii.gz`
- `DWI.nii.gz`
- `mask.nii.gz`

### 3. MRI preparation requirements
Before upload:
- T1C and DWI must already be geometrically registered to the T2WI reference space.
- The tumor mask must correspond to the T2WI reference space.
- Do **not** perform N4 bias-field correction before upload.
- Do **not** perform 1×1×1 mm³ isotropic resampling before upload.

The web tool automatically performs:
1. Input validation and geometry QC
2. N4 correction for T2WI and T1C
3. 1×1×1 mm³ resampling
4. Voxel-wise habitat map generation
5. Frozen habitat assignment to H1/H2
6. PyRadiomics feature extraction
7. HF and WT model prediction
8. Clinical and combined model prediction

### 4. Clinical variables
Enter:
- Type of laryngeal cancer:
  - Glottic
  - Supraglottic
  - Subglottic
- Clinical T stage:
  - T1
  - T2
  - T3
  - T4
- MRI-reported nodal status:
  - Negative
  - Positive
- Pathological differentiation:
  - Low differentiation
  - Low-to-moderate differentiation
  - Moderate differentiation
  - Moderate-to-high differentiation
  - High differentiation

### 5. Prediction output
The tool returns four probabilities:
- HF radiomics probability
- WT radiomics probability
- Clinical probability
- Combined probability

The displayed probability represents the estimated probability of pathological cervical LNM.

A threshold of 0.50 is additionally shown for binary classification:
- Probability < 0.50: Negative
- Probability ≥ 0.50: Positive

The continuous probability should be regarded as the primary model output.

### 6. Combined model
The combined model uses the HF radiomics probability as the radiomic score together with the four clinical predictors.

### 7. Common errors
If prediction fails, verify:
- all four files are valid NIfTI files;
- MRI sequences are correctly registered to the T2WI space;
- the tumor mask is non-empty;
- files have not already undergone N4 correction;
- the correct clinical values were selected.

### 8. Privacy
Only de-identified imaging data should be uploaded. Do not upload files containing identifiable patient information.

### 9. Disclaimer
This application is provided for research and academic evaluation. It is not intended to replace radiological assessment, pathological evaluation, multidisciplinary decision-making, or clinical judgment.
