
from pathlib import Path
import csv
import random
import numpy as np
import nibabel as nib

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

ROOT = Path(r"C:\dev\kits23-main\kits23-main")

DATA_DIR = ROOT / "preprocessed"
SPLIT_FILE = ROOT / "splits" / "train.csv"
OUTPUT_DIR = ROOT / "analysis" / "sample_patches"

PATCH_SIZE = (32, 96, 96)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# READ TRAINING PATIENTS
# -----------------------------------------

with open(SPLIT_FILE, "r") as f:
    reader = csv.DictReader(f)
    patients = [row["patient_id"] for row in reader]

print("Training patients:", len(patients))

# -----------------------------------------
# FIND A PATIENT CONTAINING A CYST
# -----------------------------------------

selected_patient = None

for patient in patients:

    mask_path = DATA_DIR / patient / "segmentation.nii.gz"

    mask = np.asanyarray(
        nib.load(str(mask_path)).dataobj
    )

    if np.any(mask == 3):
        selected_patient = patient
        break

if selected_patient is None:
    raise RuntimeError("No cyst-positive training patient found.")

print("Selected patient:", selected_patient)

# -----------------------------------------
# LOAD IMAGE AND MASK
# -----------------------------------------

patient_dir = DATA_DIR / selected_patient

image = nib.load(
    str(patient_dir / "imaging_preprocessed.nii.gz")
).get_fdata(dtype=np.float32)

mask = np.asanyarray(
    nib.load(str(patient_dir / "segmentation.nii.gz")).dataobj
)

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

if image.shape != mask.shape:
    raise ValueError("Image and mask shapes do not match!")

# -----------------------------------------
# PATCH EXTRACTION
# -----------------------------------------

def extract_patch(volume, center, patch_size):

    starts = [
        max(0, min(
            int(center[i]) - patch_size[i] // 2,
            volume.shape[i] - patch_size[i]
        ))
        for i in range(3)
    ]

    ends = [
        starts[i] + patch_size[i]
        for i in range(3)
    ]

    slices = tuple(
        slice(starts[i], ends[i])
        for i in range(3)
    )

    patch = volume[slices]

    # Pad if volume is smaller than requested patch
    padding = [
        (0, max(0, patch_size[i] - patch.shape[i]))
        for i in range(3)
    ]

    if any(pad[1] > 0 for pad in padding):
        patch = np.pad(patch, padding, mode="constant")

    return patch

# -----------------------------------------
# SAMPLE ONE PATCH PER CLASS
# -----------------------------------------

for label in [0, 1, 2, 3]:

    print(f"\nSampling class {label}...")

    if label == 0:

        # Randomly find a background center
        center = None

        for _ in range(10000):

            candidate = tuple(
                random.randrange(mask.shape[i])
                for i in range(3)
            )

            if mask[candidate] == 0:
                center = candidate
                break

        if center is None:
            raise RuntimeError("Could not find background center.")

    else:

        # Get voxel coordinates for the selected class
        coordinates = np.argwhere(mask == label)

        if len(coordinates) == 0:
            print(f"Class {label} absent in this patient. Skipping.")
            continue

        center = coordinates[
            random.randrange(len(coordinates))
        ]

        center = tuple(center)

    # Extract corresponding CT and mask patches
    image_patch = extract_patch(
        image, center, PATCH_SIZE
    )

    mask_patch = extract_patch(
        mask, center, PATCH_SIZE
    )

    # Verify patch dimensions
    assert image_patch.shape == PATCH_SIZE
    assert mask_patch.shape == PATCH_SIZE

    print("Center:", center)
    print("Image patch:", image_patch.shape)
    print("Mask patch:", mask_patch.shape)

    unique, counts = np.unique(
        mask_patch, return_counts=True
    )

    print(
        "Labels in patch:",
        dict(zip(unique.tolist(), counts.tolist()))
    )

    # Save sample
    np.savez_compressed(
        OUTPUT_DIR / f"class_{label}_patch.npz",
        image=image_patch,
        mask=mask_patch
    )

print("\nPatch sampling test completed!")
print("Saved patches:", OUTPUT_DIR)
