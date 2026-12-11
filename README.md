# KiTS23: 3D Kidney, Tumor and Cyst Segmentation

## 1. Project Overview

The objective of this project is to develop a 3D deep learning model for multi-class segmentation of kidneys, tumors, and cysts from CT scans using the KiTS23 dataset.

The long-term goal is to build a model that achieves competitive performance against existing KiTS23 segmentation approaches.

## 2. Dataset

**Dataset:** KiTS23 (Kidney Tumor Segmentation Challenge 2023)

- 489 labeled training cases available locally.
- CT scans: `imaging.nii.gz`
- Segmentation masks: `segmentation.nii.gz`

### Segmentation Labels

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

### Dataset Audit

- 489 CT scans found.
- 489 segmentation masks found.
- 489 complete image-mask pairs.
- Zero image-mask shape mismatches.
- All four label values are represented.
- 248 patients contain cyst annotations.

## 3. Proposed Modeling Approach

The initial modeling approach is based on 3D U-Net architectures.

Models to investigate:

1. A single multi-class 3D U-Net.
2. Three separate binary 3D U-Nets for kidney, tumor, and cyst segmentation.
3. nnU-Net as a benchmark.

Model selection will be based on validation performance, including Dice and Surface Dice metrics.

## 4. Completed Work

### Dataset Investigation
- Downloaded and organized the labeled KiTS23 data.
- Audited CT and segmentation file availability.
- Verified image-mask shape compatibility.
- Checked image-mask affine alignment.
- Checked NIfTI intensity scaling parameters.
- Analyzed voxel spacing, image orientation, and CT intensity distributions.
- Identified unusual low and high CT intensity values.

### Intensity Investigation
- Examined four representative 3D CT cases through slice visualizations.
- Observed low-intensity outliers mainly near the scan boundaries.
- Checked overlap with segmentation annotations on selected slices.
- Found no outlier overlap with annotations on those selected slices.

## 5. Current Work

**Full 3D intensity outlier analysis across all 489 patients.**

The analysis will measure:

- Total low-intensity outlier voxels below -1024 HU.
- Total high-intensity outlier voxels above 3071 HU.
- Estimated inside-body and outside-body outlier percentages.
- Outlier overlap with kidney, tumor, and cyst annotations.

The purpose is to determine whether intensity clipping is appropriate before model training.

## 6. Next Steps

1. Complete full 3D outlier analysis.
2. Validate the estimated body masks.
3. Decide CT intensity clipping and normalization methods.
4. Analyze class imbalance and foreground distributions.
5. Create patient-level training, validation, and test splits.
6. Implement the first 3D U-Net baseline.
7. Train and evaluate the model.
8. Compare alternative architectures and improve performance.

## 7. Project Status

**Current stage:** Dataset analysis and preprocessing investigation.

No segmentation model has been trained yet.
