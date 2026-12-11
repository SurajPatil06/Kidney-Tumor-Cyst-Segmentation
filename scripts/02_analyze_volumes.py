
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

DATASET_DIR = Path("../dataset")
OUTPUT_DIR = Path("../analysis")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

records = []

case_dirs = sorted(
    p for p in DATASET_DIR.iterdir()
    if p.is_dir() and p.name.startswith("case_")
)

print("Analyzing", len(case_dirs), "patients")

for i, case_dir in enumerate(case_dirs, 1):

    image_path = case_dir / "imaging.nii.gz"
    mask_path = case_dir / "segmentation.nii.gz"

    print(f"[{i}/{len(case_dirs)}] {case_dir.name}")

    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata(dtype=np.float32)
    mask = np.asanyarray(mask_nii.dataobj)

    # Image geometry
    image_shape = image_nii.shape
    mask_shape = mask_nii.shape

    spacing = image_nii.header.get_zooms()[:3]
    orientation = nib.aff2axcodes(image_nii.affine)

    # CT intensity analysis
    finite = np.isfinite(image)
    values = image[finite]

    if values.size:
        p01, p05, p50, p95, p99 = np.percentile(
            values, [1, 5, 50, 95, 99]
        )

        intensity_min = values.min()
        intensity_max = values.max()
        intensity_mean = values.mean()
        intensity_std = values.std()

        below_neg1024 = np.sum(values < -1024)
        above_3071 = np.sum(values > 3071)
    else:
        p01 = p05 = p50 = p95 = p99 = np.nan
        intensity_min = intensity_max = np.nan
        intensity_mean = intensity_std = np.nan
        below_neg1024 = above_3071 = 0

    # Segmentation analysis
    labels, counts = np.unique(mask, return_counts=True)

    label_counts = dict(zip(labels.tolist(), counts.tolist()))

    records.append({
        "case_id": case_dir.name,
        "image_shape": str(image_shape),
        "mask_shape": str(mask_shape),
        "shape_match": image_shape == mask_shape,
        "spacing_x": spacing[0],
        "spacing_y": spacing[1],
        "spacing_z": spacing[2],
        "orientation": str(orientation),

        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "intensity_mean": intensity_mean,
        "intensity_std": intensity_std,

        "p01": p01,
        "p05": p05,
        "p50": p50,
        "p95": p95,
        "p99": p99,

        "non_finite_voxels": int((~finite).sum()),
        "below_minus_1024": int(below_neg1024),
        "above_3071": int(above_3071),

        "label_0": label_counts.get(0, 0),
        "label_1": label_counts.get(1, 0),
        "label_2": label_counts.get(2, 0),
        "label_3": label_counts.get(3, 0),

        "unique_labels": str(labels.tolist())
    })

    del image, mask

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_DIR / "volume_analysis.csv",
    index=False
)

print("\n========== DATASET ANALYSIS ==========")

print("Total patients:", len(df))
print("Shape mismatches:", (~df["shape_match"]).sum())

print("\nVoxel spacing statistics:")
print(df[["spacing_x", "spacing_y", "spacing_z"]].describe())

print("\nOrientation counts:")
print(df["orientation"].value_counts())

print("\nCT intensity statistics:")
print(df[[
    "intensity_min",
    "intensity_max",
    "intensity_mean",
    "intensity_std",
    "p01",
    "p50",
    "p99"
]].describe())

print("\nIntensity outliers:")
print("Non-finite cases:",
      (df["non_finite_voxels"] > 0).sum())

print("Cases with values below -1024:",
      (df["below_minus_1024"] > 0).sum())

print("Cases with values above 3071:",
      (df["above_3071"] > 0).sum())

print("\nLabel presence:") 
for label in [0, 1, 2, 3]:
    print(
        f"Label {label}:",
        (df[f"label_{label}"] > 0).sum(),
        "patients"
    )

print("\nSaved: analysis/volume_analysis.csv")
