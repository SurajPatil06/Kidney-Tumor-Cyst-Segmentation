
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

# Update this path if your dataset is stored elsewhere
DATASET_DIR = Path("dataset")

records = []

case_dirs = sorted(
    p for p in DATASET_DIR.iterdir()
    if p.is_dir() and p.name.startswith("case_")
)

print(f"Total case folders: {len(case_dirs)}")

for case_dir in case_dirs:

    image_path = case_dir / "imaging.nii.gz"
    mask_path = case_dir / "segmentation.nii.gz"

    has_image = image_path.exists()
    has_mask = mask_path.exists()

    record = {
        "case_id": case_dir.name,
        "has_image": has_image,
        "has_mask": has_mask,
        "image_shape": None,
        "mask_shape": None,
        "voxel_spacing": None,
        "labels": None,
        "shape_match": None
    }

    if has_image:
        image = nib.load(str(image_path))
        record["image_shape"] = image.shape
        record["voxel_spacing"] = image.header.get_zooms()[:3]

    if has_mask:
        mask = nib.load(str(mask_path))
        record["mask_shape"] = mask.shape

        labels = np.unique(np.asanyarray(mask.dataobj))
        record["labels"] = labels.tolist()

    if has_image and has_mask:
        record["shape_match"] = (
            record["image_shape"] == record["mask_shape"]
        )

    records.append(record)

df = pd.DataFrame(records)

df.to_csv("dataset_audit.csv", index=False)

print("\n========== DATASET SUMMARY ==========")
print("Total cases:", len(df))
print("Cases with CT:", df["has_image"].sum())
print("Cases with masks:", df["has_mask"].sum())

paired = df[df["has_image"] & df["has_mask"]]

print("Complete image-mask pairs:", len(paired))
print("Missing CT:", (~df["has_image"]).sum())
print("Missing masks:", (~df["has_mask"]).sum())
print("Shape mismatches:",
      (paired["shape_match"] == False).sum())

print("\nLabel presence:")
for label in [0, 1, 2, 3]:
    count = paired["labels"].apply(
        lambda x: label in x if isinstance(x, list) else False
    ).sum()
    print(f"Label {label}: {count} patients")

print("\nAudit saved to dataset_audit.csv")
