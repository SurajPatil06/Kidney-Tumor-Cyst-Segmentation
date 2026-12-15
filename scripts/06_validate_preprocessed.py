
from pathlib import Path
import numpy as np
import nibabel as nib
import csv

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path(
    r"C:\dev\kits23-main\kits23-main\preprocessed"
)

EXPECTED_PATIENTS = 489

IMAGE_NAME = "imaging_preprocessed.nii.gz"
MASK_NAME = "segmentation.nii.gz"

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

patient_dirs = sorted(DATASET_DIR.glob("case_*"))

results = []

total_patients = len(patient_dirs)
valid_pairs = 0
missing_files = 0
shape_mismatches = 0
affine_mismatches = 0
invalid_intensity = 0
invalid_labels = 0
non_finite_images = 0

total_voxels = {0: 0, 1: 0, 2: 0, 3: 0}
patients_with_class = {1: 0, 2: 0, 3: 0}

print(f"Found {total_patients} patient folders")
print("Starting validation...\n")

for patient_dir in patient_dirs:

    patient_id = patient_dir.name

    image_path = patient_dir / IMAGE_NAME
    mask_path = patient_dir / MASK_NAME

    if not image_path.exists() or not mask_path.exists():
        missing_files += 1
        print(f"[MISSING] {patient_id}")
        continue

    try:
        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))

        image = image_nii.get_fdata(dtype=np.float32)
        mask = np.asanyarray(mask_nii.dataobj)

        # Check shapes
        shape_ok = image.shape == mask.shape

        if not shape_ok:
            shape_mismatches += 1

        # Check affine matrices
        affine_ok = np.allclose(
            image_nii.affine,
            mask_nii.affine,
            atol=1e-4
        )

        if not affine_ok:
            affine_mismatches += 1

        # Check image values
        finite_ok = np.isfinite(image).all()

        if not finite_ok:
            non_finite_images += 1

        intensity_min = float(np.nanmin(image))
        intensity_max = float(np.nanmax(image))

        intensity_ok = (
            finite_ok
            and intensity_min >= -1e-5
            and intensity_max <= 1.00001
        )

        if not intensity_ok:
            invalid_intensity += 1

        # Check segmentation labels
        unique_labels = np.unique(mask)
        labels_ok = np.isin(
            unique_labels, [0, 1, 2, 3]
        ).all()

        if not labels_ok:
            invalid_labels += 1

        # Count class voxels only when shapes match
        if shape_ok and labels_ok:
            counts = np.bincount(
                mask.astype(np.uint8).ravel(),
                minlength=4
            )

            for label in range(4):
                total_voxels[label] += int(counts[label])

            for label in [1, 2, 3]:
                if counts[label] > 0:
                    patients_with_class[label] += 1

        if (
            shape_ok
            and affine_ok
            and intensity_ok
            and labels_ok
        ):
            valid_pairs += 1

        results.append({
            "patient": patient_id,
            "shape": str(image.shape),
            "min_intensity": intensity_min,
            "max_intensity": intensity_max,
            "labels": str(unique_labels.tolist()),
            "shape_ok": shape_ok,
            "affine_ok": affine_ok,
            "intensity_ok": intensity_ok,
            "labels_ok": labels_ok,
            "finite_ok": finite_ok
        })

        print(
            f"[OK] {patient_id} | "
            f"Shape: {image.shape} | "
            f"Intensity: {intensity_min:.4f} to "
            f"{intensity_max:.4f} | "
            f"Labels: {unique_labels.tolist()}"
        )

    except Exception as error:
        print(f"[ERROR] {patient_id}: {error}")

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report_path = DATASET_DIR / "validation_report.csv"

if results:
    with open(report_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n========== VALIDATION SUMMARY ==========")

print("Expected patients:", EXPECTED_PATIENTS)
print("Found patients:", total_patients)
print("Valid image-mask pairs:", valid_pairs)

print("Missing files:", missing_files)
print("Shape mismatches:", shape_mismatches)
print("Affine mismatches:", affine_mismatches)
print("Invalid intensity volumes:", invalid_intensity)
print("Non-finite image volumes:", non_finite_images)
print("Invalid label volumes:", invalid_labels)

print("\nPatient presence by class:")

for label in [1, 2, 3]:
    print(
        f"Label {label}: "
        f"{patients_with_class[label]} patients"
    )

print("\nTotal voxel counts:")

for label in range(4):
    print(
        f"Label {label}: "
        f"{total_voxels[label]:,}"
    )

print("\nReport saved to:", report_path)

if (
    total_patients == EXPECTED_PATIENTS
    and valid_pairs == EXPECTED_PATIENTS
    and missing_files == 0
    and shape_mismatches == 0
    and affine_mismatches == 0
    and invalid_intensity == 0
    and non_finite_images == 0
    and invalid_labels == 0
):
    print("\nDATASET VALIDATION PASSED!")
else:
    print("\nDATASET VALIDATION NEEDS ATTENTION.")
