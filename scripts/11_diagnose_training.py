
import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import torch


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"C:\dev\kits23-main\kits23-main")

DATA_DIR = ROOT / "preprocessed"

TRAIN_CSV = ROOT / "splits" / "train.csv"
VAL_CSV = ROOT / "splits" / "val.csv"

MODEL_PATH = ROOT / "checkpoints" / "best_unet3d.pth"

PATCH_SIZE = (32, 96, 96)

OVERLAP = 0.5

NUM_TRAIN_PATCHES = 100

MAX_VAL_PATIENTS = 5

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
# 2. IMPORT MODEL AND DATASET FROM SCRIPT 09
# ============================================================

print("\nLoading model and dataset definitions...")

script_path = ROOT / "scripts" / "09_unet3d.py"

spec = importlib.util.spec_from_file_location(
    "unet3d_module",
    script_path
)

unet_module = importlib.util.module_from_spec(spec)

sys.modules["unet3d_module"] = unet_module

spec.loader.exec_module(unet_module)

UNet3D = unet_module.UNet3D
KidneyDataset = unet_module.KidneyDataset

print("Model and dataset definitions imported.")


# ============================================================
# 3. TRAINING PATCH DISTRIBUTION
# ============================================================

def diagnose_training_patches():

    print("\n" + "=" * 60)
    print("TEST 1: TRAINING PATCH DISTRIBUTION")
    print("=" * 60)

    dataset = KidneyDataset(
        data_dir=DATA_DIR,
        split_file=TRAIN_CSV,
        patches_per_epoch=NUM_TRAIN_PATCHES,
        patch_size=PATCH_SIZE
    )

    total_voxels = 0

    class_counts = np.zeros(4, dtype=np.int64)

    for i in range(NUM_TRAIN_PATCHES):

        image, mask = dataset[i]

        # Convert tensor to numpy if necessary.
        if torch.is_tensor(mask):
            mask = mask.cpu().numpy()

        mask = np.asarray(mask)

        unique, counts = np.unique(
            mask,
            return_counts=True
        )

        for label, count in zip(unique, counts):

            if 0 <= label <= 3:
                class_counts[int(label)] += int(count)

        total_voxels += mask.size

        if (i + 1) % 20 == 0:
            print(
                f"Processed {i + 1}/"
                f"{NUM_TRAIN_PATCHES} patches"
            )

    print("\nTRAINING PATCH VOXEL DISTRIBUTION")

    for label, name in CLASS_NAMES.items():

        count = class_counts[label]

        percentage = (
            count / total_voxels * 100
        )

        print(
            f"{name:12s}: "
            f"{count:15,} voxels "
            f"({percentage:.5f}%)"
        )

    print("\nTotal sampled voxels:", f"{total_voxels:,}")

    del dataset


# ============================================================
# 4. SLIDING WINDOW HELPERS
# ============================================================

def get_starts(volume_size, patch_size, stride):

    if volume_size <= patch_size:
        return [0]

    starts = list(
        range(
            0,
            volume_size - patch_size + 1,
            stride
        )
    )

    last = volume_size - patch_size

    if starts[-1] != last:
        starts.append(last)

    return starts


# ============================================================
# 5. GET FULL VOLUME PROBABILITIES
# ============================================================

def predict_probabilities(model, image):

    original_shape = image.shape

    # Pad if the volume is smaller than a patch.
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

    # Accumulate class probabilities.
    probability_sum = np.zeros(
        (4, D, H, W),
        dtype=np.float32
    )

    count_map = np.zeros(
        (D, H, W),
        dtype=np.float32
    )

    total_windows = (
        len(d_starts) *
        len(h_starts) *
        len(w_starts)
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

                    probs = torch.softmax(
                        logits.float(),
                        dim=1
                    )[0].cpu().numpy()

                    probability_sum[
                        :,
                        d:d + pd_,
                        h:h + ph,
                        w:w + pw
                    ] += probs

                    count_map[
                        d:d + pd_,
                        h:h + ph,
                        w:w + pw
                    ] += 1

                    window_number += 1

                    if window_number % 100 == 0:

                        print(
                            f"Windows: {window_number}/"
                            f"{total_windows}"
                        )

                    del patch, logits, probs

    # Average overlapping predictions.
    probability_sum /= np.maximum(
        count_map[None, ...],
        1
    )

    # Remove padding.
    d0, h0, w0 = pad_width

    probability_sum = probability_sum[
        :,
        d0[0]:d0[0] + original_shape[0],
        h0[0]:h0[0] + original_shape[1],
        w0[0]:w0[0] + original_shape[2]
    ]

    return probability_sum


# ============================================================
# 6. VALIDATION CLASS DISTRIBUTION AND PROBABILITIES
# ============================================================

def diagnose_validation(model):

    print("\n" + "=" * 60)
    print("TEST 2 AND 3: VALIDATION PREDICTIONS")
    print("=" * 60)

    val_df = pd.read_csv(VAL_CSV)

    patients = val_df["patient_id"].tolist()

    patients = patients[:MAX_VAL_PATIENTS]

    # Aggregate counts across all evaluated patients.
    total_gt_counts = np.zeros(4, dtype=np.int64)
    total_pred_counts = np.zeros(4, dtype=np.int64)

    # Sum of probabilities at each ground-truth class.
    probability_sums = np.zeros(
        (4, 4),
        dtype=np.float64
    )

    # Number of ground-truth voxels for each class.
    probability_counts = np.zeros(
        4,
        dtype=np.int64
    )

    # Confusion matrix:
    # rows = actual class, columns = predicted class.
    confusion = np.zeros(
        (4, 4),
        dtype=np.int64
    )

    for patient_index, patient_id in enumerate(patients):

        print("\n" + "-" * 50)
        print(
            f"Patient [{patient_index + 1}/"
            f"{len(patients)}]: {patient_id}"
        )
        print("-" * 50)

        patient_dir = DATA_DIR / patient_id

        image_path = (
            patient_dir / "imaging_preprocessed.nii.gz"
        )

        mask_path = (
            patient_dir / "segmentation.nii.gz"
        )

        image = nib.load(
            str(image_path)
        ).get_fdata(dtype=np.float32)

        target = np.asanyarray(
            nib.load(str(mask_path)).dataobj
        ).astype(np.uint8, copy=False)

        if image.shape != target.shape:
            raise ValueError(
                f"Shape mismatch in {patient_id}"
            )

        print("Volume shape:", image.shape)

        # Predict probabilities.
        probabilities = predict_probabilities(
            model,
            image
        )

        # Final class predictions.
        prediction = np.argmax(
            probabilities,
            axis=0
        ).astype(np.uint8)

        # Voxel counts.
        print("\nGround truth counts:")

        for label, name in CLASS_NAMES.items():

            count = int(np.sum(target == label))

            total_gt_counts[label] += count

            print(f"{name:12s}: {count:,}")

        print("\nPredicted counts:")

        for label, name in CLASS_NAMES.items():

            count = int(np.sum(prediction == label))

            total_pred_counts[label] += count

            print(f"{name:12s}: {count:,}")

        # Collect probabilities at ground-truth locations.
        for true_label in range(4):

            locations = target == true_label

            number = int(locations.sum())

            if number == 0:
                continue

            # Mean predicted probability of each class
            # at voxels belonging to this actual class.
            for predicted_label in range(4):

                values = probabilities[
                    predicted_label
                ][locations]

                probability_sums[
                    true_label,
                    predicted_label
                ] += values.sum(dtype=np.float64)

            probability_counts[true_label] += number

            # Confusion matrix.
            predicted_at_locations = prediction[locations]

            counts = np.bincount(
                predicted_at_locations,
                minlength=4
            )

            confusion[true_label] += counts[:4]

        del image, target, prediction, probabilities

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # AGGREGATED OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("AGGREGATED VALIDATION RESULTS")
    print("=" * 60)

    print("\nGROUND TRUTH VS PREDICTED VOXEL COUNTS")

    print(
        f"{'Class':12s} "
        f"{'Ground Truth':>16s} "
        f"{'Prediction':>16s}"
    )

    for label, name in CLASS_NAMES.items():

        print(
            f"{name:12s} "
            f"{total_gt_counts[label]:16,} "
            f"{total_pred_counts[label]:16,}"
        )

    # --------------------------------------------------------
    # PROBABILITY TABLE
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("AVERAGE PROBABILITIES AT GROUND-TRUTH VOXELS")
    print("=" * 60)

    print(
        f"{'Actual Class':12s} "
        f"{'Background':>12s} "
        f"{'Kidney':>12s} "
        f"{'Tumor':>12s} "
        f"{'Cyst':>12s}"
    )

    for true_label, name in CLASS_NAMES.items():

        number = probability_counts[true_label]

        if number == 0:
            continue

        averages = (
            probability_sums[true_label] / number
        )

        print(
            f"{name:12s} "
            + " ".join(
                f"{value:12.5f}"
                for value in averages
            )
        )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("VOXEL CONFUSION MATRIX")
    print("=" * 60)

    print(
        f"{'Actual / Pred':12s} "
        f"{'Background':>12s} "
        f"{'Kidney':>12s} "
        f"{'Tumor':>12s} "
        f"{'Cyst':>12s}"
    )

    for true_label, name in CLASS_NAMES.items():

        print(
            f"{name:12s} "
            + " ".join(
                f"{value:12,}"
                for value in confusion[true_label]
            )
        )


# ============================================================
# 7. MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("KiTS23 TRAINING DIAGNOSTICS")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    # Load trained model.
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

    print("\nBest checkpoint loaded successfully.")

    # Test 1.
    diagnose_training_patches()

    # Tests 2 and 3.
    diagnose_validation(model)

    print("\n" + "=" * 60)
    print("ALL DIAGNOSTICS COMPLETED")
    print("=" * 60)
