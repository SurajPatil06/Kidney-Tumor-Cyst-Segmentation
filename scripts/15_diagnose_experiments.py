import csv
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "preprocessed"
VAL_CSV = BASE_DIR / "splits" / "val.csv"

CHECKPOINTS = {
    "Experiment 3": BASE_DIR / "checkpoints" / "experiment_3" / "best_unet3d.pth",
    "Experiment 5": BASE_DIR / "checkpoints" / "experiment_5" / "best_unet3d.pth",
}

NUM_PATIENTS = 5
PATCH_SIZE = (32, 96, 96)
OVERLAP = 0.5
NUM_CLASSES = 4
CLASS_NAMES = ["Background", "Kidney", "Tumor", "Cyst"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. IMPORT THE EXISTING U-NET
# ============================================================

spec = importlib.util.spec_from_file_location(
    "unet_module",
    BASE_DIR / "scripts" / "09_unet3d.py"
)
unet_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unet_module)
UNet3D = unet_module.UNet3D


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def read_patient_ids(csv_path, limit):
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"No patients found in {csv_path}")

    if "patient_id" not in rows[0]:
        raise RuntimeError(
            f"'patient_id' column not found. CSV columns: {list(rows[0])}"
        )

    return [row["patient_id"] for row in rows[:limit]]


def make_starts(length, patch, stride):
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def predict_probabilities(model, image):
    """Average softmax probabilities from overlapping 3D patches."""
    original_shape = image.shape
    pd, ph, pw = PATCH_SIZE

    pad = (
        (0, max(0, pd - original_shape[0])),
        (0, max(0, ph - original_shape[1])),
        (0, max(0, pw - original_shape[2])),
    )
    padded = np.pad(image, pad, mode="constant", constant_values=0)
    d, h, w = padded.shape

    starts_d = make_starts(d, pd, max(1, int(pd * (1 - OVERLAP))))
    starts_h = make_starts(h, ph, max(1, int(ph * (1 - OVERLAP))))
    starts_w = make_starts(w, pw, max(1, int(pw * (1 - OVERLAP))))

    # CPU accumulation reduces GPU memory requirements.
    prob_sum = np.zeros((NUM_CLASSES, d, h, w), dtype=np.float32)
    count = np.zeros((d, h, w), dtype=np.float32)

    total = len(starts_d) * len(starts_h) * len(starts_w)
    done = 0

    model.eval()
    with torch.no_grad():
        for z in starts_d:
            for y in starts_h:
                for x in starts_w:
                    patch = padded[z:z+pd, y:y+ph, x:x+pw]
                    tensor = torch.from_numpy(
                        np.ascontiguousarray(patch)
                    ).float()[None, None].to(DEVICE)

                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                    prob_sum[:, z:z+pd, y:y+ph, x:x+pw] += probs
                    count[z:z+pd, y:y+ph, x:x+pw] += 1.0

                    done += 1
                    if done % 100 == 0 or done == total:
                        print(f"    Windows: {done}/{total}", end="\r")

                    del tensor, logits, probs

    prob_sum /= np.maximum(count[None], 1.0)
    return prob_sum[:, :original_shape[0], :original_shape[1], :original_shape[2]]


def load_model(checkpoint_path):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = UNet3D(in_channels=1, num_classes=NUM_CLASSES).to(DEVICE)

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    return model.eval()


def evaluate_patient(model, patient_id):
    patient_dir = DATA_DIR / patient_id
    image_path = patient_dir / "imaging_preprocessed.nii.gz"
    mask_path = patient_dir / "segmentation.nii.gz"

    if not image_path.exists() or not mask_path.exists():
        raise FileNotFoundError(f"Missing image/mask for {patient_id}")

    image = np.asarray(nib.load(str(image_path)).dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(str(mask_path)).dataobj, dtype=np.uint8)

    if image.shape != gt.shape:
        raise ValueError(
            f"{patient_id}: image shape {image.shape} != mask shape {gt.shape}"
        )

    probs = predict_probabilities(model, image)
    pred = np.argmax(probs, axis=0).astype(np.uint8)

    # Rows = actual labels; columns = predicted labels.
    confusion = np.bincount(
        gt.astype(np.int64).ravel() * NUM_CLASSES + pred.astype(np.int64).ravel(),
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    gt_counts = np.bincount(gt.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    pred_counts = np.bincount(pred.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]

    # Mean softmax probability for each predicted class at each GT class.
    probability_means = np.full((NUM_CLASSES, NUM_CLASSES), np.nan)
    for actual in range(NUM_CLASSES):
        mask = (gt == actual)
        if np.any(mask):
            probability_means[actual] = probs[:, mask].mean(axis=1)

    return confusion, gt_counts, pred_counts, probability_means


def print_results(name, results):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    gt_total = np.zeros(NUM_CLASSES, dtype=np.int64)
    pred_total = np.zeros(NUM_CLASSES, dtype=np.int64)
    probability_sum = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    probability_count = np.zeros(NUM_CLASSES, dtype=np.int64)

    for patient_id, (cm, gt, pred, pmean) in results.items():
        confusion += cm
        gt_total += gt
        pred_total += pred
        for actual in range(NUM_CLASSES):
            if gt[actual] > 0 and np.all(np.isfinite(pmean[actual])):
                probability_sum[actual] += pmean[actual] * gt[actual]
                probability_count[actual] += gt[actual]

    print("\n" + "=" * 72)
    print(f"{name.upper()} - AGGREGATED DIAGNOSTICS")
    print("=" * 72)

    print("\nGROUND TRUTH VS PREDICTED VOXEL COUNTS")
    print(f"{'Class':<14}{'Ground Truth':>18}{'Prediction':>18}")
    for i, label in enumerate(CLASS_NAMES):
        print(f"{label:<14}{gt_total[i]:>18,}{pred_total[i]:>18,}")

    print("\nCONFUSION MATRIX (rows=actual, columns=predicted)")
    print(f"{'Actual / Pred':<14}" + "".join(f"{x:>14}" for x in ["BG", "Kidney", "Tumor", "Cyst"]))
    for i, label in enumerate(CLASS_NAMES):
        print(f"{label:<14}" + "".join(f"{v:>14,}" for v in confusion[i]))

    print("\nAVERAGE CLASS PROBABILITIES AT GROUND-TRUTH VOXELS")
    print(f"{'Actual class':<14}" + "".join(f"{x:>14}" for x in ["BG", "Kidney", "Tumor", "Cyst"]))
    for i, label in enumerate(CLASS_NAMES):
        if probability_count[i] == 0:
            continue
        means = probability_sum[i] / probability_count[i]
        print(f"{label:<14}" + "".join(f"{v:>14.5f}" for v in means))

    print("\nFOREGROUND DICE FROM AGGREGATED CONFUSION MATRIX")
    dices = []
    for i in range(1, NUM_CLASSES):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        dice = (2 * tp / denom) if denom else 0.0
        dices.append(dice)
        print(f"{CLASS_NAMES[i]} Dice: {dice:.6f}")
    print(f"Mean foreground Dice: {np.mean(dices):.6f}")


# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("=" * 72)
    print("EXPERIMENT 3 VS EXPERIMENT 5 - DIAGNOSTICS")
    print("=" * 72)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    patients = read_patient_ids(VAL_CSV, NUM_PATIENTS)
    print("\nSame validation patients for both models:", patients)
    print("Inference: 50% overlapping patches; average softmax probabilities.")

    for experiment_name, checkpoint_path in CHECKPOINTS.items():
        print("\n" + "#" * 72)
        print(f"Loading {experiment_name}: {checkpoint_path}")
        print("#" * 72)

        model = load_model(checkpoint_path)
        results = {}

        for index, patient_id in enumerate(patients, start=1):
            print(f"\n{experiment_name} - patient {index}/{len(patients)}: {patient_id}")
            results[patient_id] = evaluate_patient(model, patient_id)

        print_results(experiment_name, results)
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 72)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
