
import sys
import csv
import random
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"C:\dev\kits23-main\kits23-main")

SCRIPT_09 = ROOT / "scripts" / "09_unet3d.py"

DATA_DIR = ROOT / "preprocessed"

TRAIN_CSV = ROOT / "splits" / "train.csv"
VAL_CSV = ROOT / "splits" / "val.csv"

EXPERIMENT_DIR = ROOT / "checkpoints" / "experiment_3"

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL_PATH = (
    EXPERIMENT_DIR / "best_unet3d.pth"
)

LATEST_MODEL_PATH = (
    EXPERIMENT_DIR / "latest_unet3d.pth"
)

HISTORY_PATH = (
    EXPERIMENT_DIR / "training_history.csv"
)


# Training configuration

EPOCHS = 10

MAX_TRAIN_BATCHES = 200

MAX_VAL_PATIENTS = 5

BATCH_SIZE = 1

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 1e-5

PATCH_SIZE = (32, 96, 96)

PATCHES_PER_EPOCH = 1000

CACHE_SIZE = 1

CLASS_PROBABILITIES = {
    0: 0.50,
    1: 0.25,
    2: 0.15,
    3: 0.10
}

CLASS_WEIGHTS = [0.25, 1.0, 3.0, 5.0]

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 3. IMPORT EXISTING U-NET IMPLEMENTATION
# ============================================================

print("\nLoading existing U-Net implementation...")

spec = importlib.util.spec_from_file_location(
    "unet3d_module",
    SCRIPT_09
)

unet_module = importlib.util.module_from_spec(spec)

sys.modules["unet3d_module"] = unet_module

spec.loader.exec_module(unet_module)


UNet3D = unet_module.UNet3D

KidneyDataset = unet_module.KidneyDataset

train_one_epoch = unet_module.train_one_epoch

validate_model = unet_module.validate_model


# Make sure the imported dataset uses our sampling settings.

unet_module.CLASS_PROBABILITIES = CLASS_PROBABILITIES

unet_module.PATCH_SIZE = PATCH_SIZE

unet_module.PATCHES_PER_EPOCH = PATCHES_PER_EPOCH

unet_module.CACHE_SIZE = CACHE_SIZE


# ============================================================
# 4. WEIGHTED DICE + CROSS ENTROPY LOSS
# ============================================================

class WeightedDiceCELoss(nn.Module):

    def __init__(
        self,
        num_classes=4,
        class_weights=None,
        smooth=1e-5
    ):

        super().__init__()

        self.num_classes = num_classes

        self.smooth = smooth

        if class_weights is None:
            class_weights = [1.0] * num_classes

        weights = torch.tensor(
            class_weights,
            dtype=torch.float32
        )

        self.register_buffer(
            "class_weights",
            weights
        )

        self.ce = nn.CrossEntropyLoss(
            weight=self.class_weights
        )

    def forward(self, predictions, targets):

        # Weighted cross entropy
        ce_loss = self.ce(
            predictions,
            targets
        )

        # Softmax probabilities
        probabilities = torch.softmax(
            predictions.float(),
            dim=1
        )

        # One-hot target masks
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
# 5. MAIN TRAINING
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("KiTS23 - EXPERIMENT 3")
    print("Class-Weighted Dice + Cross Entropy")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\nExperiment configuration:")

    print("Epochs:", EPOCHS)

    print("Training batches:", MAX_TRAIN_BATCHES)

    print("Validation patients:", MAX_VAL_PATIENTS)

    print("Patch size:", PATCH_SIZE)

    print("Sampling probabilities:", CLASS_PROBABILITIES)

    print("Class weights:", CLASS_WEIGHTS)


    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print("\nLoading training dataset...")

    train_dataset = KidneyDataset(
        data_dir=DATA_DIR,
        split_file=TRAIN_CSV,
        patches_per_epoch=PATCHES_PER_EPOCH,
        patch_size=PATCH_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = UNet3D(
        in_channels=1,
        num_classes=4
    ).to(DEVICE)

    print(
        "\nModel parameters:",
        sum(p.numel() for p in model.parameters())
    )


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = WeightedDiceCELoss(
        num_classes=4,
        class_weights=CLASS_WEIGHTS
    ).to(DEVICE)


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
        enabled=(DEVICE.type == "cuda")
    )


    # --------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------

    history = []

    best_dice = -1.0


    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 65)

        print(f"EPOCH {epoch}/{EPOCHS}")

        print("=" * 65)


        if DEVICE.type == "cuda":

            torch.cuda.reset_peak_memory_stats()


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            scaler=scaler,
            max_batches=MAX_TRAIN_BATCHES
        )


        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        val_dice = validate_model(
            model=model,
            val_csv=VAL_CSV,
            data_dir=DATA_DIR,
            device=DEVICE,
            max_patients=MAX_VAL_PATIENTS
        )


        current_mean_dice = val_dice["mean"]


        # ----------------------------------------------------
        # UPDATE BEST CHECKPOINT
        # ----------------------------------------------------

        is_best = current_mean_dice > best_dice

        if is_best:

            best_dice = current_mean_dice

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "train_loss": train_loss,
                    "val_dice": val_dice,
                    "best_dice": best_dice,
                    "class_weights": CLASS_WEIGHTS,
                    "class_probabilities": CLASS_PROBABILITIES
                },
                BEST_MODEL_PATH
            )

            print("\nNew best model saved!")


        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "train_loss": train_loss,
                "val_dice": val_dice,
                "best_dice": best_dice,
                "class_weights": CLASS_WEIGHTS,
                "class_probabilities": CLASS_PROBABILITIES
            },
            LATEST_MODEL_PATH
        )


        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_kidney_dice": val_dice[1],
                "val_tumor_dice": val_dice[2],
                "val_cyst_dice": val_dice[3],
                "val_mean_dice": current_mean_dice
            }
        )


        # ----------------------------------------------------
        # SAVE CSV AFTER EVERY EPOCH
        # ----------------------------------------------------

        with open(
            HISTORY_PATH,
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=history[0].keys()
            )

            writer.writeheader()

            writer.writerows(history)


        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print("\nEpoch summary")

        print("-" * 45)

        print("Epoch:", epoch)

        print("Training loss:", round(train_loss, 5))

        print(
            "Kidney Dice:",
            round(val_dice[1], 5)
        )

        print(
            "Tumor Dice:",
            round(val_dice[2], 5)
        )

        print(
            "Cyst Dice:",
            round(val_dice[3], 5)
        )

        print(
            "Mean Dice:",
            round(current_mean_dice, 5)
        )

        print("\nLatest checkpoint saved.")

        if DEVICE.type == "cuda":

            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
            )

            print(
                "Peak GPU memory:",
                round(peak_memory, 3),
                "GB"
            )


    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 65)

    print("EXPERIMENT 3 COMPLETED")

    print("=" * 65)

    print("Best validation Dice:", best_dice)

    print("Best model:", BEST_MODEL_PATH)

    print("Latest model:", LATEST_MODEL_PATH)

    print("Training history:", HISTORY_PATH)


# ============================================================
# 6. RUN
# ============================================================

if __name__ == "__main__":

    main()
