
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

DATASET_DIR = Path("../dataset")
OUTPUT_DIR = Path("../analysis")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

records = []

for case_dir in sorted(DATASET_DIR.glob("case_*")):

    image_path = case_dir / "imaging.nii.gz"
    mask_path = case_dir / "segmentation.nii.gz"

    if not image_path.exists() or not mask_path.exists():
        continue

    nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = nii.get_fdata(dtype=np.float32)

    below = image < -1024
    above = image > 3071

    low_values = image[below]
    high_values = image[above]

    # Most frequent unusual values
    low_unique, low_counts = np.unique(
        low_values, return_counts=True
    )
    high_unique, high_counts = np.unique(
        high_values, return_counts=True
    )

    low_order = np.argsort(low_counts)[::-1][:10]
    high_order = np.argsort(high_counts)[::-1][:10]

    low_top = [
        (float(low_unique[i]), int(low_counts[i]))
        for i in low_order
    ]

    high_top = [
        (float(high_unique[i]), int(high_counts[i]))
        for i in high_order
    ]

    affine_diff = np.max(
        np.abs(nii.affine - mask_nii.affine)
    )

    records.append({
        "case_id": case_dir.name,
        "min": float(np.min(image)),
        "max": float(np.max(image)),
        "below_minus_1024": int(below.sum()),
        "above_3071": int(above.sum()),
        "low_top_values": str(low_top),
        "high_top_values": str(high_top),

        "image_dtype": str(nii.header.get_data_dtype()),
        "slope": float(nii.dataobj.slope),
        "intercept": float(nii.dataobj.inter),

        "affine_max_difference": float(affine_diff),
        "affine_match": bool(
            np.allclose(nii.affine, mask_nii.affine)
        ),

        "image_qform_code": int(nii.header["qform_code"]),
        "image_sform_code": int(nii.header["sform_code"]),

        "mask_qform_code": int(mask_nii.header["qform_code"]),
        "mask_sform_code": int(mask_nii.header["sform_code"])
    })

    del image

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_DIR / "intensity_geometry_investigation.csv",
    index=False
)

print("\n========== INTENSITY OUTLIERS ==========")

print("\nCases with values below -1024:")
print(
    df[df["below_minus_1024"] > 0][
        ["case_id", "min", "below_minus_1024", "low_top_values"]
    ].to_string(index=False)
)

print("\nCases with values above 3071:")
print(
    df[df["above_3071"] > 0][
        ["case_id", "max", "above_3071", "high_top_values"]
    ].to_string(index=False)
)

print("\n========== GEOMETRY ==========")

print("Cases analyzed:", len(df))
print("Affine mismatches:", (~df["affine_match"]).sum())

print("\nScaling information:")
print(df[["slope", "intercept"]].describe())

print("\nSaved investigation CSV.")
