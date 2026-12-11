
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = Path("../dataset")
OUTPUT_DIR = Path("../analysis/intensity_visualizations")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

CASES = [
    "case_00000",
    "case_00066",
    "case_00097",
    "case_00245"
]

for case_id in CASES:

    print("Processing:", case_id)

    case_dir = DATASET_DIR / case_id

    image_nii = nib.load(str(case_dir / "imaging.nii.gz"))
    mask_nii = nib.load(str(case_dir / "segmentation.nii.gz"))

    image = image_nii.get_fdata(dtype=np.float32)
    mask = np.asanyarray(mask_nii.dataobj)

    # Use axis 0 for slice selection.
    # Select the slice containing the largest foreground area.
    foreground_per_slice = np.count_nonzero(
        mask > 0, axis=(1, 2)
    )

    slice_idx = int(np.argmax(foreground_per_slice))

    ct_slice = image[slice_idx]
    mask_slice = mask[slice_idx]

    low_outlier = ct_slice < -1024
    high_outlier = ct_slice > 3071

    print("Slice:", slice_idx)
    print("Low outlier voxels:", int(low_outlier.sum()))
    print("High outlier voxels:", int(high_outlier.sum()))

    print(
        "Low outliers inside annotation:",
        int(np.sum(low_outlier & (mask_slice > 0)))
    )

    print(
        "High outliers inside annotation:",
        int(np.sum(high_outlier & (mask_slice > 0)))
    )

    # Visualization only: original CT values remain unchanged.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(
        ct_slice.T,
        cmap="gray",
        origin="lower",
        vmin=-1024,
        vmax=1500
    )
    axes[0].set_title(f"{case_id}: CT")

    axes[1].imshow(
        ct_slice.T,
        cmap="gray",
        origin="lower",
        vmin=-1024,
        vmax=1500
    )

    low_display = np.ma.masked_where(
        ~low_outlier.T, low_outlier.T
    )

    axes[1].imshow(
        low_display,
        cmap="Blues",
        alpha=0.8,
        origin="lower"
    )
    axes[1].set_title("Low intensity outliers")

    axes[2].imshow(
        ct_slice.T,
        cmap="gray",
        origin="lower",
        vmin=-1024,
        vmax=1500
    )

    high_display = np.ma.masked_where(
        ~high_outlier.T, high_outlier.T
    )

    axes[2].imshow(
        high_display,
        cmap="autumn",
        alpha=0.8,
        origin="lower"
    )

    # Add annotation boundaries
    axes[2].contour(
        mask_slice.T > 0,
        levels=[0.5],
        colors=["lime"],
        linewidths=0.7,
        origin="lower"
    )

    axes[2].set_title("High outliers + annotations")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    save_path = OUTPUT_DIR / f"{case_id}.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

    del image, mask

print("\nVisualizations saved:", OUTPUT_DIR)
