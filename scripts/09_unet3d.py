
# ============================================================
# KiTS23: 3D U-NET + DATASET + PATCH SAMPLING
# ============================================================

# ============================================================
# 1. IMPORTS
# ============================================================

import csv
import random
from pathlib import Path
from collections import OrderedDict

import numpy as np
import nibabel as nib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT = Path(r"C:\dev\kits23-main\kits23-main")

DATA_DIR = ROOT / "preprocessed"
TRAIN_CSV = ROOT / "splits" / "train.csv"

PATCH_SIZE = (32, 96, 96)

CLASS_PROBABILITIES = {
    0: 0.50,  # Background
    1: 0.25,  # Kidney
    2: 0.15,  # Tumor
    3: 0.10   # Cyst
}

PATCHES_PER_EPOCH = 1000

# Number of complete patients kept in RAM
CACHE_SIZE = 1

# ============================================================
# TRAINING CONFIGURATION
# ============================================================

EPOCHS = 10

# Start small to check training speed and stability
MAX_TRAIN_BATCHES = 200

# Validate one complete patient initially
MAX_VAL_PATIENTS = 5

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-5

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_unet3d.pth"
LATEST_MODEL_PATH = CHECKPOINT_DIR / "latest_unet3d.pth"


# ============================================================
# 3. 3D U-NET MODEL
# ============================================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        groups = min(8, out_channels)

        self.block = nn.Sequential(

            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):

    def __init__(self, in_channels=1, num_classes=4):

        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, 8)
        self.enc2 = ConvBlock(8, 16)
        self.enc3 = ConvBlock(16, 32)

        # Bottleneck
        self.bottleneck = ConvBlock(32, 64)

        self.pool = nn.MaxPool3d(kernel_size=2)

        # Decoder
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

        # Four output classes:
        # 0 = Background
        # 1 = Kidney
        # 2 = Tumor
        # 3 = Cyst

        self.final = nn.Conv3d(
            8,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e3)
        )

        # Decoder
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
# 4. LOSS FUNCTION: DICE + CROSS ENTROPY
# ============================================================

class DiceCELoss(nn.Module):

    def __init__(self, num_classes=4, smooth=1e-5):

        super().__init__()

        self.num_classes = num_classes
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, predictions, targets):

        # Cross entropy
        ce_loss = self.ce(predictions, targets)

        # Softmax probabilities
        probabilities = torch.softmax(
            predictions.float(),
            dim=1
        )

        # One-hot encode target masks
        targets_onehot = F.one_hot(
            targets,
            num_classes=self.num_classes
        )

        targets_onehot = targets_onehot.permute(
            0, 4, 1, 2, 3
        ).float()

        # Dice calculation
        dimensions = (0, 2, 3, 4)

        intersection = torch.sum(
            probabilities * targets_onehot,
            dim=dimensions
        )

        denominator = torch.sum(
            probabilities + targets_onehot,
            dim=dimensions
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        # Exclude background from Dice loss
        dice_loss = 1.0 - dice[1:].mean()

        return ce_loss + dice_loss



# ============================================================
# 5. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler,
    max_batches=10
):

    model.train()

    running_loss = 0.0

    for batch_idx, (images, masks) in enumerate(loader):

        if batch_idx >= max_batches:
            break

        images = images.to(
            device,
            non_blocking=True
        )

        masks = masks.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision forward pass
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):

            predictions = model(images)

            loss = criterion(
                predictions,
                masks
            )

        # Backpropagation
        scaler.scale(loss).backward()

        # Unscale before gradient clipping
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Optimizer update
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        print(
            f"Batch [{batch_idx + 1}/{max_batches}] "
            f"Loss: {loss.item():.4f}"
        )

        del images, masks, predictions, loss

    average_loss = running_loss / min(
        max_batches,
        len(loader)
    )

    return average_loss


# ============================================================
# 4. DATASET AND PATCH SAMPLING
# ============================================================

class KidneyDataset(Dataset):

    def __init__(
        self,
        data_dir,
        split_file,
        patches_per_epoch=1000,
        patch_size=(32, 96, 96)
    ):

        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch

        self.cache = OrderedDict()

        # Read training patient IDs
        with open(split_file, "r", newline="") as f:

            reader = csv.DictReader(f)

            self.patients = [
                row["patient_id"] for row in reader
            ]

        if not self.patients:
            raise ValueError("No training patients found.")

        # Identify patients containing cysts
        self.cyst_patients = []
        self.other_patients = []

        for patient in self.patients:

            mask_path = (
                self.data_dir /
                patient /
                "segmentation.nii.gz"
            )

            mask_nii = nib.load(str(mask_path))

            mask = np.asanyarray(mask_nii.dataobj)

            if np.any(mask == 3):
                self.cyst_patients.append(patient)
            else:
                self.other_patients.append(patient)

            del mask, mask_nii

        if not self.cyst_patients:
            raise ValueError("No cyst-positive training patients.")

        print("Training patients:", len(self.patients))
        print("Cyst-positive patients:", len(self.cyst_patients))
        print("Cyst-negative patients:", len(self.other_patients))

    def __len__(self):
        return self.patches_per_epoch

    # --------------------------------------------------------
    # LOAD PATIENT
    # --------------------------------------------------------

    def load_patient(self, patient):

        if patient in self.cache:

            self.cache.move_to_end(patient)

            return self.cache[patient]

        patient_dir = self.data_dir / patient

        image_path = (
            patient_dir / "imaging_preprocessed.nii.gz"
        )

        mask_path = (
            patient_dir / "segmentation.nii.gz"
        )

        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))

        image = image_nii.get_fdata(
            dtype=np.float32
        )

        mask = np.asanyarray(
            mask_nii.dataobj
        ).astype(np.uint8, copy=False)

        if image.shape != mask.shape:
            raise ValueError(
                f"Image-mask shape mismatch: {patient}"
            )

        self.cache[patient] = (image, mask)

        if len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)

        return image, mask

    # --------------------------------------------------------
    # SAMPLE A VALID CENTER VOXEL
    # --------------------------------------------------------

    def sample_center(self, mask, label):

        if label == 0:

            # Background is abundant.
            while True:

                center = tuple(
                    random.randrange(mask.shape[i])
                    for i in range(3)
                )

                if mask[center] == 0:
                    return center

        # Find voxels belonging to the selected class.
        # flatnonzero uses less memory than a 3-column
        # coordinate array from np.argwhere.

        indices = np.flatnonzero(
            mask.ravel() == label
        )

        if len(indices) == 0:
            raise RuntimeError(
                f"Patient does not contain label {label}."
            )

        flat_index = int(
            indices[random.randrange(len(indices))]
        )

        center = np.unravel_index(
            flat_index,
            mask.shape
        )

        return center

    # --------------------------------------------------------
    # EXTRACT PATCH
    # --------------------------------------------------------

    def extract_patch(self, volume, center):

        starts = []

        for axis in range(3):

            start = (
                center[axis] -
                self.patch_size[axis] // 2
            )

            start = max(
                0,
                min(
                    start,
                    volume.shape[axis] -
                    self.patch_size[axis]
                )
            )

            starts.append(start)

        slices = tuple(
            slice(
                starts[i],
                starts[i] + self.patch_size[i]
            )
            for i in range(3)
        )

        patch = volume[slices]

        # Pad if a volume dimension is smaller
        # than the requested patch dimension.

        padding = [
            (
                0,
                max(
                    0,
                    self.patch_size[i] - patch.shape[i]
                )
            )
            for i in range(3)
        ]

        if any(p[1] > 0 for p in padding):

            patch = np.pad(
                patch,
                padding,
                mode="constant"
            )

        return patch

    # --------------------------------------------------------
    # GET ONE TRAINING PATCH
    # --------------------------------------------------------

    def __getitem__(self, index):

        # Select a class according to sampling probabilities.
        label = random.choices(
            list(CLASS_PROBABILITIES.keys()),
            weights=list(CLASS_PROBABILITIES.values()),
            k=1
        )[0]

        # Select a patient containing the chosen class.
        if label == 3:
            patient = random.choice(self.cyst_patients)
        else:
            patient = random.choice(self.patients)

        image, mask = self.load_patient(patient)

        center = self.sample_center(mask, label)

        image_patch = self.extract_patch(
            image,
            center
        )

        mask_patch = self.extract_patch(
            mask,
            center
        )

        # Add channel dimension to CT.
        image_patch = torch.from_numpy(
            np.ascontiguousarray(image_patch[None])
        ).float()

        mask_patch = torch.from_numpy(
            np.ascontiguousarray(mask_patch)
        ).long()

        return image_patch, mask_patch







VAL_CSV = ROOT / "splits" / "val.csv"

# Start with one patient for testing
MAX_VAL_PATIENTS = 1

# 50% overlap between neighboring patches
VAL_OVERLAP = 0.5


# ============================================================
# VALIDATION: SLIDING WINDOW INFERENCE
# ============================================================

def get_sliding_window_starts(volume_size, patch_size, stride):

    if volume_size <= patch_size:
        return [0]

    starts = list(
        range(0, volume_size - patch_size + 1, stride)
    )

    # Ensure the final part of the volume is covered
    last_start = volume_size - patch_size

    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


def sliding_window_predict(
    model,
    image,
    device,
    patch_size=PATCH_SIZE,
    overlap=VAL_OVERLAP
):

    model.eval()

    original_shape = image.shape

    # Pad dimensions smaller than the patch size
    padding = []

    for axis in range(3):

        missing = max(
            0,
            patch_size[axis] - image.shape[axis]
        )

        padding.append((0, missing))

    if any(p[1] > 0 for p in padding):

        image = np.pad(
            image,
            padding,
            mode="constant"
        )

    D, H, W = image.shape

    stride = tuple(
        max(1, int(p * (1 - overlap)))
        for p in patch_size
    )

    d_starts = get_sliding_window_starts(
        D, patch_size[0], stride[0]
    )

    h_starts = get_sliding_window_starts(
        H, patch_size[1], stride[1]
    )

    w_starts = get_sliding_window_starts(
        W, patch_size[2], stride[2]
    )

    # Store class predictions on CPU.
    # uint8 reduces RAM consumption.
    votes = np.zeros(
        (4, D, H, W),
        dtype=np.uint8
    )

    total_windows = (
        len(d_starts) *
        len(h_starts) *
        len(w_starts)
    )

    window_number = 0

    print("Volume shape:", original_shape)
    print("Sliding windows:", total_windows)

    with torch.inference_mode():

        for d in d_starts:

            for h in h_starts:

                for w in w_starts:

                    patch = image[
                        d:d + patch_size[0],
                        h:h + patch_size[1],
                        w:w + patch_size[2]
                    ]

                    patch = np.ascontiguousarray(
                        patch[None, None]
                    )

                    patch_tensor = torch.from_numpy(
                        patch
                    ).to(
                        device,
                        non_blocking=True
                    )

                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=(device.type == "cuda")
                    ):

                        logits = model(patch_tensor)

                    prediction = (
                        torch.argmax(logits, dim=1)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                        .astype(np.uint8)
                    )

                    # Accumulate class votes on CPU
                    for class_id in range(4):

                        votes[
                            class_id,
                            d:d + patch_size[0],
                            h:h + patch_size[1],
                            w:w + patch_size[2]
                        ] += (
                            prediction == class_id
                        ).astype(np.uint8)

                    window_number += 1

                    if window_number % 100 == 0:

                        print(
                            f"Processed windows: "
                            f"{window_number}/{total_windows}"
                        )

                    del patch_tensor, logits, prediction

    # Majority voting between overlapping windows
    final_prediction = np.argmax(
        votes,
        axis=0
    ).astype(np.uint8)

    # Remove padding
    final_prediction = final_prediction[
        :original_shape[0],
        :original_shape[1],
        :original_shape[2]
    ]

    return final_prediction


# ============================================================
# DICE METRICS
# ============================================================

def calculate_dice_statistics(prediction, target):

    statistics = {}

    for class_id in range(1, 4):

        pred_class = prediction == class_id
        target_class = target == class_id

        intersection = np.count_nonzero(
            pred_class & target_class
        )

        pred_count = np.count_nonzero(pred_class)
        target_count = np.count_nonzero(target_class)

        statistics[class_id] = {
            "intersection": int(intersection),
            "predicted": int(pred_count),
            "ground_truth": int(target_count)
        }

    return statistics


def calculate_final_dice(statistics):

    results = {}

    for class_id in range(1, 4):

        values = statistics[class_id]

        denominator = (
            values["predicted"] +
            values["ground_truth"]
        )

        if denominator == 0:
            dice = 1.0
        else:
            dice = (
                2.0 * values["intersection"]
            ) / denominator

        results[class_id] = dice

    results["mean"] = np.mean(
        [
            results[1],
            results[2],
            results[3]
        ]
    )

    return results


# ============================================================
# VALIDATION LOOP
# ============================================================

def validate_model(
    model,
    val_csv,
    data_dir,
    device,
    max_patients=None
):

    # Read validation patient IDs
    with open(val_csv, "r", newline="") as f:

        reader = csv.DictReader(f)

        patients = [
            row["patient_id"] for row in reader
        ]

    if max_patients is not None:

        patients = patients[:max_patients]

    print("\nValidation patients:", len(patients))

    # Accumulate statistics across patients
    total_statistics = {
        class_id: {
            "intersection": 0,
            "predicted": 0,
            "ground_truth": 0
        }
        for class_id in range(1, 4)
    }

    for patient_index, patient in enumerate(patients):

        print("\n" + "=" * 55)
        print(
            f"Patient [{patient_index + 1}/{len(patients)}]: "
            f"{patient}"
        )
        print("=" * 55)

        patient_dir = Path(data_dir) / patient

        image_path = (
            patient_dir / "imaging_preprocessed.nii.gz"
        )

        mask_path = (
            patient_dir / "segmentation.nii.gz"
        )

        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))

        image = image_nii.get_fdata(
            dtype=np.float32
        )

        target = np.asanyarray(
            mask_nii.dataobj
        ).astype(np.uint8, copy=False)

        if image.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {patient}"
            )

        # Predict complete volume
        prediction = sliding_window_predict(
            model=model,
            image=image,
            device=device
        )

        # Calculate statistics
        patient_statistics = calculate_dice_statistics(
            prediction,
            target
        )

        for class_id in range(1, 4):

            for key in (
                "intersection",
                "predicted",
                "ground_truth"
            ):

                total_statistics[class_id][key] += (
                    patient_statistics[class_id][key]
                )

        print("\nPatient prediction complete.")

        del image, target, prediction
        del image_nii, mask_nii

    # Final aggregate Dice
    results = calculate_final_dice(
        total_statistics
    )

    print("\n" + "=" * 55)
    print("VALIDATION RESULTS")
    print("=" * 55)

    print(f"Kidney Dice: {results[1]:.4f}")
    print(f"Tumor Dice:  {results[2]:.4f}")
    print(f"Cyst Dice:   {results[3]:.4f}")
    print(f"Mean Dice:   {results['mean']:.4f}")

    print("=" * 55)

    return results


# ============================================================
# MAIN: TRAINING + VALIDATION
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nDevice:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    train_dataset = KidneyDataset(
        data_dir=DATA_DIR,
        split_file=TRAIN_CSV,
        patches_per_epoch=PATCHES_PER_EPOCH,
        patch_size=PATCH_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = UNet3D(
        in_channels=1,
        num_classes=4
    ).to(device)

    print(
        "\nTotal parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = DiceCELoss(
        num_classes=4
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # MIXED PRECISION
    # --------------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    # --------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------

    history = []

    best_dice = -1.0

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 60)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            max_batches=MAX_TRAIN_BATCHES
        )

        print(f"\nTraining loss: {train_loss:.4f}")

        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        val_results = validate_model(
            model=model,
            val_csv=VAL_CSV,
            data_dir=DATA_DIR,
            device=device,
            max_patients=MAX_VAL_PATIENTS
        )

        val_dice = val_results["mean"]

        print("\nEpoch summary")
        print("-" * 40)
        print(f"Epoch: {epoch + 1}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation mean Dice: {val_dice:.4f}")

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_loss": train_loss,
            "val_dice": val_dice,
            "best_dice": best_dice
        }

        torch.save(
            checkpoint,
            LATEST_MODEL_PATH
        )

        print("\nLatest checkpoint saved.")

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_dice > best_dice:

            best_dice = val_dice

            checkpoint["best_dice"] = best_dice

            torch.save(
                checkpoint,
                BEST_MODEL_PATH
            )

            print("New best model saved!")

        # ----------------------------------------------------
        # RECORD HISTORY
        # ----------------------------------------------------

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_kidney_dice": val_results[1],
            "val_tumor_dice": val_results[2],
            "val_cyst_dice": val_results[3],
            "val_mean_dice": val_dice
        })

        if device.type == "cuda":

            peak_memory = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(
                f"Peak GPU memory: {peak_memory:.3f} GB"
            )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_path = ROOT / "training_history.csv"

    with open(
        history_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_kidney_dice",
                "val_tumor_dice",
                "val_cyst_dice",
                "val_mean_dice"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best validation Dice:", best_dice)
    print("Best model:", BEST_MODEL_PATH)
    print("Latest model:", LATEST_MODEL_PATH)
    print("Training history:", history_path)
