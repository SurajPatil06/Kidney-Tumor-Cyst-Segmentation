# KiTS23: 3D Kidney Tumor and Cyst Segmentation

## Project Overview

This project develops a 3D deep learning-based multi-class segmentation model to identify kidneys, tumors, and cysts from CT scans using the KiTS23 dataset.

The objective is to build a 3D U-Net model that predicts four classes:

| Label | Class |
|---|---|
| 0 | Background |
| 1 | Kidney |
| 2 | Tumor |
| 3 | Cyst |

## Dataset

- Dataset: KiTS23
- Usable labelled cases: 489
- Training cases: 391
- Validation cases: 98
- Input modality: 3D CT scans
- Image format: NIfTI (`.nii.gz`)
- Segmentation format: NIfTI (`.nii.gz`)

The dataset was audited to check image-mask pairs, dimensions, affine information, voxel intensities, and segmentation labels.

## Data Preprocessing

The following preprocessing steps were performed:

1. Loaded CT scans and segmentation masks.
2. Checked image and mask dimensions and affine consistency.
3. Clipped CT intensities to the range [-1024, 3071] HU.
4. Normalized CT intensities to [0, 1].
5. Preserved segmentation labels as integer values.
6. Created patient-level training and validation splits.

## Model Architecture

A compact 3D U-Net was implemented using PyTorch.

Architecture details:

- Input: Single-channel 3D CT patches.
- Output: Four segmentation classes.
- Encoder-decoder structure.
- 3D convolution layers.
- Group Normalization.
- ReLU activation.
- Max pooling and transposed convolution.
- Skip connections between encoder and decoder.
- Total parameters: Approximately 350,836.

**Patch size:** 32 × 96 × 96 voxels.

**Prediction:** 3D sliding-window inference with 50% overlap and majority voting.

## Experiments

Several experiments were conducted to investigate class imbalance and improve segmentation performance.

| Experiment | Main modification | Best validation mean Dice |
|---|---|---:|
| Experiment 1 | Baseline Dice + Cross Entropy | 0.0100 |
| Experiment 2 | Modified class-aware patch sampling | 0.1391 |
| Experiment 3 | Weighted Cross Entropy + Dice Loss | 0.1645 |
| Experiment 4 | Focal Tversky Loss | 0.0278 |
| Experiment 5 | Weighted Cross Entropy + Focal Tversky | 0.1638 |

Experiment 3 achieved the best result among these initial five-patient experiment comparisons.

The experiments helped identify the importance of class-aware sampling and loss functions for imbalanced medical segmentation data.

## Final Model Training and Results

After the preliminary experiments, the selected 3D U-Net pipeline was trained for 20 epochs and evaluated on the complete 98-patient validation set.

### Final Validation Metrics

| Class | Dice Score |
|---|---:|
| Kidney | 0.6223 |
| Tumor | 0.1029 |
| Cyst | 0.0000 |
| **Mean Dice** | **0.2417** |

The model achieved its strongest segmentation performance for kidneys. Tumor segmentation remains challenging, while cyst segmentation requires further improvement.

These results indicate that class imbalance and the difficulty of identifying smaller structures remain important challenges.

## Project Structure

```text
KiTS23/
│
├── scripts/
│   └── 09_unet3d.py
│
├── models/
├── experiments/
├── splits/
├── visualizations/
│
├── checkpoints/
│   └── final_training/
│
├── training_history.csv
├── README.md
└── requirements.txt
```

*The exact folder structure may vary depending on the current development files.*

## Technologies Used

- Python
- PyTorch
- MONAI / medical imaging tools
- NumPy
- NiBabel
- Matplotlib
- 3D U-Net
- NIfTI medical imaging format

## Current Progress

- [x] Dataset audit and validation
- [x] CT preprocessing
- [x] Patient-level train-validation split
- [x] 3D U-Net implementation
- [x] Preliminary experiments
- [x] Final model training
- [x] Full validation evaluation
- [x] Training history and visualization
- [x] Local Streamlit demonstration application

## Future Improvements

- Improve tumor and cyst segmentation.
- Investigate more effective loss functions for rare classes.
- Explore larger 3D architectures such as nnU-Net and MedNeXt.
- Improve inference and visualization.
- Compare results against established KiTS23 benchmarks.

## Disclaimer

This project is an academic research and learning project. Its segmentation outputs are experimental and are not intended for clinical diagnosis or medical decision-making.
