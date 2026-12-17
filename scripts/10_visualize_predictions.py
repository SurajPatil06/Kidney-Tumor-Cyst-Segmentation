
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"C:\dev\kits23-main\kits23-main")

DATA_DIR = ROOT / "preprocessed"
VAL_CSV = ROOT / "splits" / "val.csv"

MODEL_PATH = ROOT / "checkpoints" / "best_unet3d.pth"

PATCH_SIZE = (32, 96, 96)
OVERLAP = 0.5

# Select a validation patient.
# None means use the first patient in val.csv.
PATIENT_ID = None

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = {
    0: "Background",
    1: "Kidney",
    2: "Tumor",
    3: "Cyst"
}


# ============================================================
# 2. MODEL ARCHITECTURE
# Must match the training architecture exactly.
# ============================================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        groups = min(8, out_channels)

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):

    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()

        self.enc1 = ConvBlock(in_channels, 8)
        self.enc2 = ConvBlock(8, 16)
        self.enc3 = ConvBlock(16, 32)

        self.bottleneck = ConvBlock(32, 64)

        self.pool = nn.MaxPool3d(2)

        self.up3 = nn.ConvTranspose3d(
            64, 32, kernel_size=2, stride=2
        )
        self.dec3 = ConvBlock(64, 32)

        self.up2 = nn.ConvTranspose3d(
            32, 16, kernel_size=2, stride=2
        )
        self.dec2 = ConvBlock(32, 16)

        self.up1 = nn.ConvTranspose3d(
            16, 8, kernel_size=2, stride=2
        )
        self.dec1 = ConvBlock(16, 8)

        self.final = nn.Conv3d(8, num_classes, kernel_size=1)

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.final(d1)


# ============================================================
# 3. SLIDING WINDOW HELPERS
# ============================================================

def get_starts(volume_size, patch_size, stride):

    if volume_size <= patch_size:
        return [0]

    starts = list(
        range(0, volume_size - patch_size + 1, stride)
    )

    last = volume_size - patch_size

    if starts[-1] != last:
        starts.append(last)

    return starts


def sliding_window_predict(model, image):

    original_shape = image.shape

    pad_width = []

    for size, patch in zip(original_shape, PATCH_SIZE):

        if size < patch:
            total = patch - size
            before = total // 2
            after = total - before
        else:
            before = 0
            after = 0

        pad_width.append((before, after))

    image = np.pad(
        image,
        pad_width,
        mode="constant",
        constant_values=0
    )

    D, H, W = image.shape

    pd_, ph, pw = PATCH_SIZE

    sd = max(1, int(pd_ * (1 - OVERLAP)))
    sh = max(1, int(ph * (1 - OVERLAP)))
    sw = max(1, int(pw * (1 - OVERLAP)))

    d_starts = get_starts(D, pd_, sd)
    h_starts = get_starts(H, ph, sh)
    w_starts = get_starts(W, pw, sw)

    # Accumulate probabilities instead of class votes.
    probability_sum = np.zeros(
        (4, D, H, W), dtype=np.float32
    )

    count_map = np.zeros(
        (D, H, W), dtype=np.float32
    )

    total_windows = (
        len(d_starts) * len(h_starts) * len(w_starts)
    )

    window_number = 0

    model.eval()

    with torch.inference_mode():

        for d in d_starts:
            for h in h_starts:
                for w in w_starts:

                    patch = image[
                        d:d + pd_,
                        h:h + ph,
                        w:w + pw
                    ]

                    patch = torch.from_numpy(
                        patch.astype(np.float32)
                    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

                    if DEVICE.type == "cuda":

                        with torch.autocast(
                            device_type="cuda",
                            dtype=torch.float16
                        ):
                            logits = model(patch)

                    else:
                        logits = model(patch)

                    probabilities = torch.softmax(
                        logits.float(), dim=1
                    )

                    probabilities = probabilities[0].cpu().numpy()

                    probability_sum[
                        :,
                        d:d + pd_,
                        h:h + ph,
                        w:w + pw
                    ] += probabilities

                    count_map[
                        d:d + pd_,
                        h:h + ph,
                        w:w + pw
                    ] += 1

                    window_number += 1

                    if window_number % 100 == 0:
                        print(
                            f"Processed {window_number}/"
                            f"{total_windows} windows"
                        )

                    del patch, logits, probabilities

    # Average overlapping predictions.
    probability_sum /= np.maximum(count_map[None, ...], 1)

    prediction = np.argmax(
        probability_sum, axis=0
    ).astype(np.uint8)

    # Remove any padding.
    d0, h0, w0 = pad_width

    prediction = prediction[
        d0[0]:d0[0] + original_shape[0],
        h0[0]:h0[0] + original_shape[1],
        w0[0]:w0[0] + original_shape[2]
    ]

    return prediction


# ============================================================
# 4. LOAD PATIENT DATA
# ============================================================

def load_patient(patient_id):

    patient_dir = DATA_DIR / patient_id

    image_path = patient_dir / "imaging_preprocessed.nii.gz"
    mask_path = patient_dir / "segmentation.nii.gz"

    image = nib.load(str(image_path)).get_fdata(
        dtype=np.float32
    )

    mask = nib.load(str(mask_path)).get_fdata(
        dtype=np.float32
    ).astype(np.uint8)

    return image, mask


# ============================================================
# 5. DICE CALCULATION
# ============================================================

def calculate_dice(prediction, target):

    results = {}

    for label, name in CLASS_NAMES.items():

        if label == 0:
            continue

        pred_binary = prediction == label
        target_binary = target == label

        intersection = np.logical_and(
            pred_binary, target_binary
        ).sum()

        pred_count = pred_binary.sum()
        target_count = target_binary.sum()

        denominator = pred_count + target_count

        if denominator == 0:
            dice = 1.0
        else:
            dice = (
                2.0 * intersection / denominator
            )

        results[name] = dice

    return results


# ============================================================
# 6. VISUALIZE RESULTS
# ============================================================

def visualize_results(image, target, prediction, patient_id):

    # Select a slice containing kidney annotation.
    kidney_slices = np.where(
        np.any(target == 1, axis=(1, 2))
    )[0]

    if len(kidney_slices) > 0:
        slice_index = kidney_slices[len(kidney_slices) // 2]
    else:
        slice_index = image.shape[0] // 2

    ct_slice = image[slice_index]
    target_slice = target[slice_index]
    prediction_slice = prediction[slice_index]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    axes[0, 0].imshow(ct_slice, cmap="gray")
    axes[0, 0].set_title("Original CT")

    axes[0, 1].imshow(
        target_slice, vmin=0, vmax=3, cmap="jet"
    )
    axes[0, 1].set_title("Ground Truth")

    axes[1, 0].imshow(
        prediction_slice, vmin=0, vmax=3, cmap="jet"
    )
    axes[1, 0].set_title("Model Prediction")

    axes[1, 1].imshow(ct_slice, cmap="gray")
    axes[1, 1].imshow(
        prediction_slice,
        vmin=1,
        vmax=3,
        cmap="jet",
        alpha=0.5
    )
    axes[1, 1].set_title("Prediction Overlay")

    for ax in axes.flat:
        ax.axis("off")

    plt.suptitle(
        f"KiTS23 Prediction - {patient_id} - Slice {slice_index}"
    )

    plt.tight_layout()

    output_dir = ROOT / "visualizations"
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / f"{patient_id}_comparison.png"

    plt.savefig(output_path, dpi=150)
    plt.show()

    print(f"\nVisualization saved: {output_path}")


# ============================================================
# 7. MAIN
# ============================================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load validation patient list.
    val_df = pd.read_csv(VAL_CSV)

    if PATIENT_ID is None:
        patient_id = val_df.iloc[0]["patient_id"]
    else:
        patient_id = PATIENT_ID

    if patient_id not in val_df["patient_id"].values:
        raise ValueError(
            f"{patient_id} is not in the validation split."
        )

    print("\nSelected patient:", patient_id)

    # Load model.
    model = UNet3D().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Best model loaded successfully.")

    # Load patient.
    image, target = load_patient(patient_id)

    print("Image shape:", image.shape)
    print("Mask shape:", target.shape)

    # Ground truth counts.
    print("\nGROUND TRUTH VOXEL COUNTS")

    for label, name in CLASS_NAMES.items():
        count = np.sum(target == label)
        print(f"{name}: {count:,}")

    # Run prediction.
    print("\nRunning sliding-window prediction...")

    prediction = sliding_window_predict(
        model, image
    )

    print("\nPREDICTED VOXEL COUNTS")

    for label, name in CLASS_NAMES.items():
        count = np.sum(prediction == label)
        print(f"{name}: {count:,}")

    # Dice scores.
    dice_results = calculate_dice(
        prediction, target
    )

    print("\nPATIENT DICE SCORES")

    for name, score in dice_results.items():
        print(f"{name}: {score:.4f}")

    # Visualize.
    visualize_results(
        image,
        target,
        prediction,
        patient_id
    )

    print("\nDiagnostic completed!")
