
import nibabel as nib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy import ndimage

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path(r"C:\dev\kits23-main\kits23-main\dataset")

OUTPUT_DIR = Path("analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

LOW_THRESHOLD = -1024
HIGH_THRESHOLD = 3071

# Threshold used to estimate the patient body
BODY_THRESHOLD = -500

# ==========================================
# BODY MASK GENERATION
# ==========================================

def create_body_mask(ct):
    """
    Estimate the body region slice by slice.

    Axis 0 is used as the slice axis based on
    the orientation observed in our dataset.
    """

    body = np.zeros(ct.shape, dtype=bool)

    for i in range(ct.shape[0]):

        slice_ct = ct[i]

        binary = slice_ct > BODY_THRESHOLD

        # Find connected components
        labeled, num_features = ndimage.label(binary)

        if num_features == 0:
            continue

        # Select the largest component
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0

        largest_component = np.argmax(sizes)

        slice_body = labeled == largest_component

        # Fill internal holes
        slice_body = ndimage.binary_fill_holes(slice_body)

        body[i] = slice_body

    return body


# ==========================================
# ANALYZE ONE PATIENT
# ==========================================

def analyze_patient(patient_dir):

    patient_id = patient_dir.name

    image_path = patient_dir / "imaging.nii.gz"
    mask_path = patient_dir / "segmentation.nii.gz"

    print("Processing:", patient_id)

    image = nib.load(str(image_path))
    segmentation = nib.load(str(mask_path))

    ct = image.get_fdata(dtype=np.float32)
    mask = np.asanyarray(segmentation.dataobj)

    if ct.shape != mask.shape:
        raise ValueError(f"Shape mismatch: {patient_id}")

    # Outlier masks
    low = ct < LOW_THRESHOLD
    high = ct > HIGH_THRESHOLD

    # Estimate body region
    body = create_body_mask(ct)

    # Inside/outside body
    low_inside = low & body
    low_outside = low & ~body

    high_inside = high & body
    high_outside = high & ~body

    low_total = int(np.count_nonzero(low))
    high_total = int(np.count_nonzero(high))

    # Safe percentage calculation
    def percentage(part, total):
        return 100 * part / total if total else 0.0

    result = {
        "patient": patient_id,

        "low_total": low_total,
        "low_inside_body": int(np.count_nonzero(low_inside)),
        "low_outside_body": int(np.count_nonzero(low_outside)),

        "low_inside_pct": percentage(
            np.count_nonzero(low_inside), low_total
        ),

        "low_outside_pct": percentage(
            np.count_nonzero(low_outside), low_total
        ),

        "high_total": high_total,
        "high_inside_body": int(np.count_nonzero(high_inside)),
        "high_outside_body": int(np.count_nonzero(high_outside)),

        "high_inside_pct": percentage(
            np.count_nonzero(high_inside), high_total
        ),

        "high_outside_pct": percentage(
            np.count_nonzero(high_outside), high_total
        ),
    }

    # ======================================
    # OVERLAP WITH EACH ANNOTATION
    # ======================================

    for label, name in [
        (1, "kidney"),
        (2, "tumor"),
        (3, "cyst")
    ]:

        annotation = mask == label

        result[f"low_{name}_overlap"] = int(
            np.count_nonzero(low & annotation)
        )

        result[f"high_{name}_overlap"] = int(
            np.count_nonzero(high & annotation)
        )

    print(
        f"  Low: {low_total:,} | "
        f"High: {high_total:,}"
    )

    return result


# ==========================================
# PROCESS ALL PATIENTS
# ==========================================

patient_dirs = sorted(
    p for p in DATASET_DIR.glob("case_*")
    if p.is_dir()
    and (p / "imaging.nii.gz").exists()
    and (p / "segmentation.nii.gz").exists()
)

print("=" * 55)
print("FULL 3D OUTLIER ANALYSIS")
print("Patients found:", len(patient_dirs))
print("=" * 55)

results = []
errors = []

for patient_dir in patient_dirs:

    try:
        result = analyze_patient(patient_dir)
        results.append(result)

    except Exception as e:
        print("ERROR:", patient_dir.name, e)
        errors.append({
            "patient": patient_dir.name,
            "error": str(e)
        })


# ==========================================
# SAVE PATIENT-WISE RESULTS
# ==========================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "full_3d_outlier_analysis.csv"
df.to_csv(csv_path, index=False)

if errors:
    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR / "outlier_analysis_errors.csv",
        index=False
    )


# ==========================================
# OVERALL SUMMARY
# ==========================================

columns_to_sum = [
    "low_total",
    "low_inside_body",
    "low_outside_body",
    "high_total",
    "high_inside_body",
    "high_outside_body",
    "low_kidney_overlap",
    "high_kidney_overlap",
    "low_tumor_overlap",
    "high_tumor_overlap",
    "low_cyst_overlap",
    "high_cyst_overlap"
]

print("\n" + "=" * 55)
print("OVERALL 3D OUTLIER SUMMARY")
print("=" * 55)

print("Successfully processed:", len(df))
print("Failed patients:", len(errors))

for column in columns_to_sum:

    total = int(df[column].sum())

    print(f"{column}: {total:,}")

low_total = int(df["low_total"].sum())
high_total = int(df["high_total"].sum())

low_inside = int(df["low_inside_body"].sum())
high_inside = int(df["high_inside_body"].sum())

print("\nLOW OUTLIERS")
print("Inside body (%):", round(
    100 * low_inside / low_total, 4
) if low_total else 0)

print("Outside body (%):", round(
    100 * (low_total - low_inside) / low_total, 4
) if low_total else 0)

print("\nHIGH OUTLIERS")
print("Inside body (%):", round(
    100 * high_inside / high_total, 4
) if high_total else 0)

print("Outside body (%):", round(
    100 * (high_total - high_inside) / high_total, 4
) if high_total else 0)

print("\nSaved:", csv_path)
print("=" * 55)
