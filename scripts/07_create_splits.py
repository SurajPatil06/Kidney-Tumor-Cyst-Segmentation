
from pathlib import Path
import random
import csv

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

DATASET_DIR = Path(
    r"C:\dev\kits23-main\kits23-main\preprocessed"
)

OUTPUT_DIR = Path(
    r"C:\dev\kits23-main\kits23-main\splits"
)

MASK_NAME = "segmentation.nii.gz"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

# -----------------------------------------
# FIND PATIENTS
# -----------------------------------------

import nibabel as nib
import numpy as np

random.seed(RANDOM_SEED)

patient_dirs = sorted(DATASET_DIR.glob("case_*"))

cyst_positive = []
cyst_negative = []

print("Checking cyst presence...")

for patient_dir in patient_dirs:

    mask_path = patient_dir / MASK_NAME

    mask = np.asanyarray(
        nib.load(str(mask_path)).dataobj
    )

    if np.any(mask == 3):
        cyst_positive.append(patient_dir.name)
    else:
        cyst_negative.append(patient_dir.name)

print("Total patients:", len(patient_dirs))
print("Cyst-positive:", len(cyst_positive))
print("Cyst-negative:", len(cyst_negative))

# -----------------------------------------
# STRATIFIED SPLIT
# -----------------------------------------

random.shuffle(cyst_positive)
random.shuffle(cyst_negative)

def split_group(group):

    train_count = round(len(group) * TRAIN_RATIO)

    train = group[:train_count]
    val = group[train_count:]

    return train, val

train_positive, val_positive = split_group(
    cyst_positive
)

train_negative, val_negative = split_group(
    cyst_negative
)

train_patients = train_positive + train_negative
val_patients = val_positive + val_negative

random.shuffle(train_patients)
random.shuffle(val_patients)

# -----------------------------------------
# SAVE CSV FILES
# -----------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_csv(filename, patients):

    with open(OUTPUT_DIR / filename, "w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(["patient_id"])

        for patient in patients:
            writer.writerow([patient])

save_csv("train.csv", train_patients)
save_csv("val.csv", val_patients)

# -----------------------------------------
# SUMMARY
# -----------------------------------------

print("\n========== SPLIT SUMMARY ==========")

print("Training patients:", len(train_patients))
print("Validation patients:", len(val_patients))

print("\nTraining cyst-positive:", len(train_positive))
print("Training cyst-negative:", len(train_negative))

print("\nValidation cyst-positive:", len(val_positive))
print("Validation cyst-negative:", len(val_negative))

print("\nFiles saved in:", OUTPUT_DIR)
print("Split generation completed!")
