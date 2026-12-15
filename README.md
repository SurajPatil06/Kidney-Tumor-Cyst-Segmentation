# KiTS23: 3D Kidney, Tumor and Cyst Segmentation

## Project Overview

This project aims to develop a deep learning model for multi-class segmentation of kidneys, tumors, and cysts from CT scans using the KiTS23 dataset.

The objective is to build a 3D segmentation model that identifies four classes:

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

Our initial approach is a four-class 3D U-Net. More advanced architectures and alternative segmentation pipelines may be explored later.

## Dataset

- Dataset: KiTS23
- Labeled training cases: 489
- CT scans: 489
- Segmentation masks: 489
- Image-mask pairs: 489
- Cyst-positive cases: 248

Each patient contains:
- `imaging.nii.gz`
- `segmentation.nii.gz`

## Project Structure

```text
KiTS23-Project/
│
├── scripts/
│   ├── 01_dataset_audit.py
│   ├── 02_analyze_volumes.py
│   ├── 03_investigate_outliers.py
│   ├── 04_visualize_intensity_outliers.py
│   ├── 04_full_3d_outlier_analysis.py
│   ├── 05_preprocess_data.py
│   ├── 06_validate_preprocessed.py
│   ├── 07_create_splits.py
│   └── 08_test_patch_sampler.py
│
├── analysis/
│   └── sample_patches/
│
├── splits/
│   ├── train.csv
│   └── val.csv
│
├── preprocessed/
│   └── case_XXXXX/
│       ├── imaging_preprocessed.nii.gz
│       └── segmentation.nii.gz
│
├── README.md
└── .gitignore
```

*Note: Dataset and analysis directories may be excluded from Git if they contain large generated files.*

## Data Analysis

Initial analysis was performed on 120 patients, followed by a complete dataset audit covering all 489 labeled cases.

### Dataset integrity

- 489 CT scans and 489 segmentation masks found.
- All image-mask shapes matched.
- All image-mask affine matrices matched.
- NIfTI scaling slope and intercept were verified.
- No non-finite CT values were found in the audit.

### Voxel spacing

The dataset has anisotropic voxel spacing:

- First axis: mean approximately 3.36 mm.
- Second axis: mean approximately 0.80 mm.
- Third axis: mean approximately 0.80 mm.

### Class imbalance

Full-dataset voxel counts:

| Class | Voxel count | Percentage |
|---|---:|---:|
| Background | 24,799,091,219 | 99.171% |
| Kidney | 157,959,782 | 0.632% |
| Tumor | 45,661,388 | 0.183% |
| Cyst | 3,766,459 | 0.015% |

Cysts are particularly underrepresented, making class-aware sampling and suitable segmentation losses important.

## Preprocessing

All 489 patients have been preprocessed.

The selected intensity preprocessing pipeline is:

1. Clip CT intensities to [-1024, 3071].
2. Normalize intensities to [0, 1].
3. Save preprocessed CT volumes as float32.
4. Preserve segmentation labels as uint8.
5. Preserve image geometry and verify image-mask alignment.

The preprocessing pipeline is implemented in:

`05_preprocess_data.py`

## Preprocessing Validation

All 489 preprocessed patients passed validation.

| Validation check | Result |
|---|---:|
| Expected patients | 489 |
| Found patients | 489 |
| Valid image-mask pairs | 489 |
| Missing files | 0 |
| Shape mismatches | 0 |
| Affine mismatches | 0 |
| Invalid intensity volumes | 0 |
| Non-finite image volumes | 0 |
| Invalid label volumes | 0 |

## Training and Validation Split

A patient-level 80:20 split was created, stratified by cyst presence.

| Split | Patients | Cyst-positive | Cyst-negative |
|---|---:|---:|---:|
| Training | 391 | 198 | 193 |
| Validation | 98 | 50 | 48 |
| Total | 489 | 248 | 241 |

The split files are stored in `splits/`.

## Patch Sampling

Because complete 3D CT volumes are computationally expensive, the initial training approach uses smaller 3D patches.

Initial patch dimensions:

`32 × 96 × 96`

Class-aware sampling is being developed to increase exposure to kidney, tumor, and cyst regions during training.

A preliminary patch extraction test successfully extracted patches centered on background, kidney, tumor, and cyst voxels.

## Current Model

**Next development milestone: Four-class 3D U-Net**

Planned configuration:

- Input channels: 1
- Output channels: 4
- Architecture: 3D U-Net
- Loss: Dice Loss + Cross Entropy
- Optimizer: Adam
- Training: Patch-based
- Evaluation: Class-wise Dice score

## Evaluation

Due to severe class imbalance, ordinary voxel accuracy will not be used as the primary evaluation metric.

The main evaluation measures will include:

- Dice Similarity Coefficient (DSC)
- Class-wise segmentation performance
- Surface Dice, where applicable
- Visual inspection of predicted masks

## Current Progress

- [x] Dataset acquisition and organization
- [x] Dataset structure audit
- [x] CT intensity analysis
- [x] Outlier investigation
- [x] Preprocessing of 489 patients
- [x] Preprocessed dataset validation
- [x] Patient-level train/validation split
- [x] Initial class-aware patch extraction test
- [ ] PyTorch 3D U-Net implementation
- [ ] Model training
- [ ] Validation and evaluation
- [ ] Advanced model experiments

## Research Goal

Develop a reliable 3D deep learning segmentation model for kidney, tumor, and cyst identification, with the longer-term goal of achieving competitive performance on KiTS23 evaluation metrics.

The official first-place benchmark shown in our project analysis has an average Dice of 0.835 and average Surface Dice of 0.723. These are reference targets, not results achieved by this project.