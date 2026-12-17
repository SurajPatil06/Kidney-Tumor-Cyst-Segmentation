# KiTS23: 3D Kidney, Tumor and Cyst Segmentation

## Project Overview

This project aims to develop a 3D deep learning-based multi-class segmentation model to identify kidneys, tumors, and cysts from CT scans using the KiTS23 dataset.

The model predicts four classes:

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

Our initial architecture is a four-class 3D U-Net. The project focuses on addressing severe class imbalance and improving segmentation performance for smaller structures, particularly tumors and cysts.

## Dataset

- **Dataset:** KiTS23
- **Labeled cases:** 489
- **CT scans:** 489
- **Segmentation masks:** 489
- **Valid image-mask pairs:** 489
- **Cyst-positive cases:** 248
- **Cyst-negative cases:** 241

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
│   ├── 08_test_patch_sampler.py
│   ├── 09_unet3d.py
│   ├── 10_visualize_predictions.py
│   ├── 11_diagnose_training.py
│   ├── 12_experiment3.py
│   ├── 13_experiment4.py
│   ├── 14_experiment5.py
│   ├── 15_diagnose_experiments.py
│   └── 16_final_train.py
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
├── checkpoints/
│   ├── experiment_3/
│   ├── experiment_5/
│   └── final_training/
│
├── README.md
└── .gitignore
```

*Note: Large datasets, checkpoints, and generated outputs are excluded from Git where appropriate.*

## Data Analysis

Initial exploratory analysis was performed on 120 patients, followed by a complete dataset audit covering all 489 labeled cases.

### Dataset Integrity

- 489 CT scans and 489 segmentation masks found.
- All image-mask shapes matched.
- All image-mask affine matrices matched.
- NIfTI scaling slope and intercept were checked.
- No non-finite CT values were found.
- No invalid segmentation labels were found.

### Voxel Spacing

The dataset has anisotropic voxel spacing:

| Axis | Mean spacing |
|---|---:|
| First axis | 3.36 mm |
| Second axis | 0.80 mm |
| Third axis | 0.80 mm |

### Class Imbalance

Full-dataset voxel distribution:

| Class | Voxel count | Percentage |
|---|---:|---:|
| Background | 24,799,091,219 | 99.171% |
| Kidney | 157,959,782 | 0.632% |
| Tumor | 45,661,388 | 0.183% |
| Cyst | 3,766,459 | 0.015% |

Tumors and cysts occupy a very small proportion of the total voxels. This makes class-aware sampling and suitable loss functions important for model training.

## Preprocessing

All 489 patients have been preprocessed.

The preprocessing pipeline includes:

1. Clipping CT intensities to [-1024, 3071] HU.
2. Normalizing CT intensities to [0, 1].
3. Saving preprocessed CT volumes as float32.
4. Preserving segmentation labels as uint8.
5. Preserving image geometry and verifying image-mask alignment.

Preprocessing is implemented in:

`05_preprocess_data.py`

### Preprocessing Validation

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

Full 3D CT volumes are computationally expensive to process. Therefore, the model uses patch-based training.

- Patch dimensions: `32 × 96 × 96`
- Batch size: `1`
- Class-aware patch sampling
- Sampling probabilities:

| Class | Sampling probability |
|---|---:|
| Background | 0.50 |
| Kidney | 0.25 |
| Tumor | 0.15 |
| Cyst | 0.10 |

The patch sampler was tested to verify extraction around background, kidney, tumor, and cyst voxels.

## Model Architecture

The initial model is a compact four-class 3D U-Net implemented using PyTorch.

| Component | Configuration |
|---|---|
| Architecture | 3D U-Net |
| Input channels | 1 |
| Output channels | 4 |
| Parameters | 350,836 |
| Input patch | 32 × 96 × 96 |
| Normalization | Group Normalization |
| Activation | ReLU |
| Optimizer | AdamW |
| Inference | Sliding-window prediction |

The model uses encoder and decoder blocks with skip connections to preserve spatial information.

Implementation:

`09_unet3d.py`

## Model Experiments

Five training experiments were conducted to investigate the effect of patch sampling and loss functions.

All experiments used the same compact 3D U-Net architecture and the same patient-level data split.

| Experiment | Loss function | Main change |
|---|---|---|
| Experiment 1 | Dice + Cross Entropy | Initial baseline |
| Experiment 2 | Dice + Cross Entropy | Modified patch sampling |
| Experiment 3 | Weighted Cross Entropy + Dice | Added class weights |
| Experiment 4 | Focal Tversky | Tested Focal Tversky loss alone |
| Experiment 5 | Weighted Cross Entropy + Focal Tversky | Combined loss functions |

### Experiment Results

Best reported validation mean Dice for each experiment:

| Experiment | Best Mean Dice |
|---|---:|
| Experiment 1 | 0.0100 |
| Experiment 2 | 0.1391 |
| Experiment 3 | **0.1645** |
| Experiment 4 | 0.0278 |
| Experiment 5 | 0.1638 |

*These results were obtained using the original validation configuration with five validation patients. They are preliminary results, not full-dataset evaluation results.*

### Best Experiment: Experiment 3

Experiment 3 achieved the highest reported validation mean Dice among the five experiments.

Configuration:

- Loss: Weighted Cross Entropy + Dice Loss
- Class weights: `[0.25, 1.0, 3.0, 5.0]`
- Learning rate: `0.0001`
- Weight decay: `0.00001`
- Epochs: `10`
- Training batches per epoch: `200`
- Validation patients: `5`

Best validation result:

| Metric | Dice |
|---|---:|
| Kidney | 0.4934 |
| Tumor | 0.0000 |
| Cyst | 0.0000 |
| Mean | **0.1645** |

Although kidney segmentation improved, tumor and cyst segmentation remain major challenges.

### Diagnostic Analysis

Additional diagnostics compared the Experiment 3 and Experiment 5 checkpoints.

The analysis showed:

- Both models produced very similar predictions.
- Kidney regions were overpredicted.
- Tumor predictions were extremely limited.
- Cyst predictions were absent in the diagnostic evaluation.
- Tumor and cyst voxels were frequently classified as background or kidney.

These findings indicate that further improvements are required, especially for the minority classes.

## Evaluation

The primary evaluation metric is the Dice Similarity Coefficient (DSC).

Additional evaluation will include:

- Class-wise Dice scores.
- Mean Dice score.
- Ground-truth versus predicted voxel distributions.
- Confusion matrices.
- Visual comparison of predicted and ground-truth masks.
- Surface Dice, where applicable.

Because of severe class imbalance, overall voxel accuracy is not considered a sufficient measure of segmentation performance.

## Current Progress

- [x] Dataset acquisition and organization
- [x] Dataset structure audit
- [x] CT intensity analysis
- [x] Outlier investigation
- [x] Preprocessing of all 489 patients
- [x] Preprocessed dataset validation
- [x] Patient-level train/validation split
- [x] Patch sampler implementation and testing
- [x] PyTorch 3D U-Net implementation
- [x] Baseline training
- [x] Experiment 2: Modified patch sampling
- [x] Experiment 3: Weighted Cross Entropy + Dice
- [x] Experiment 4: Focal Tversky
- [x] Experiment 5: Combined loss
- [x] Prediction visualization and diagnostic analysis
- [ ] Final U-Net training
- [ ] Evaluation on all 98 validation patients
- [ ] Further improvement of tumor and cyst segmentation
- [ ] Advanced architecture experiments

## Next Steps

The next stage is final training using Experiment 3 as the starting configuration because it achieved the best reported validation mean Dice.

The planned workflow is:

1. Run the final training pipeline.
2. Save the best and latest model checkpoints separately.
3. Monitor training loss and validation Dice.
4. Evaluate the selected checkpoint on all 98 validation patients.
5. Analyze class-wise performance and prediction errors.
6. Investigate improvements for tumor and cyst segmentation.

The full validation evaluation will provide a more representative assessment than the earlier five-patient experiments.

## Research Goal

The long-term goal is to develop a reliable 3D deep learning model for kidney, tumor, and cyst segmentation from CT scans.

The official first-place benchmark referenced in our project analysis reports an average Dice of 0.835 and average Surface Dice of 0.723.

These are external reference targets, not results achieved by this project. The current model is an experimental baseline, and further research and optimization are required to improve its performance.
