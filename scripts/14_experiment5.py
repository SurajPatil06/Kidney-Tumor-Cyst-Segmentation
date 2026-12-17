
import os
import csv
import random
import importlib.util

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# 1. IMPORT EXISTING U-NET IMPLEMENTATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

spec = importlib.util.spec_from_file_location(
    "unet_module",
    os.path.join(BASE_DIR, "scripts", "09_unet3d.py")
)

unet_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unet_module)

UNet3D = unet_module.UNet3D
KidneyDataset = unet_module.KidneyDataset
train_one_epoch = unet_module.train_one_epoch
validate_model = unet_module.validate_model


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = os.path.join(BASE_DIR, "preprocessed")

TRAIN_CSV = os.path.join(
    BASE_DIR, "splits", "train.csv"
)

VAL_CSV = os.path.join(
    BASE_DIR, "splits", "val.csv"
)

PATCH_SIZE = (32, 96, 96)
PATCHES_PER_EPOCH = 1000

BATCH_SIZE = 1

EPOCHS = 10
MAX_TRAIN_BATCHES = 200
MAX_VAL_PATIENTS = 5

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

CACHE_SIZE = 1

CLASS_PROBABILITIES = {
    0: 0.50,
    1: 0.25,
    2: 0.15,
    3: 0.10
}


# ============================================================
# 3. EXPERIMENT OUTPUT DIRECTORY
# ============================================================

EXPERIMENT_DIR = os.path.join(
    BASE_DIR,
    "checkpoints",
    "experiment_5"
)

os.makedirs(EXPERIMENT_DIR, exist_ok=True)

BEST_CHECKPOINT = os.path.join(
    EXPERIMENT_DIR,
    "best_unet3d.pth"
)

LATEST_CHECKPOINT = os.path.join(
    EXPERIMENT_DIR,
    "latest_unet3d.pth"
)

HISTORY_FILE = os.path.join(
    EXPERIMENT_DIR,
    "training_history.csv"
)


# Update shared module settings.
unet_module.CLASS_PROBABILITIES = CLASS_PROBABILITIES
unet_module.PATCH_SIZE = PATCH_SIZE
unet_module.PATCHES_PER_EPOCH = PATCHES_PER_EPOCH
unet_module.CACHE_SIZE = CACHE_SIZE


# ============================================================
# 4. WEIGHTED CROSS ENTROPY + FOCAL TVERSKY LOSS
# ============================================================

class CombinedLoss(nn.Module):

    def __init__(
        self,
        class_weights=(0.25, 1.0, 3.0, 5.0),
        alpha=0.3,
        beta=0.7,
        gamma=1.33,
        focal_tversky_weight=0.5,
        smooth=1e-6
    ):

        super().__init__()

        weights = torch.tensor(
            class_weights,
            dtype=torch.float32
        )

        self.register_buffer("class_weights", weights)

        self.ce = nn.CrossEntropyLoss(
            weight=self.class_weights
        )

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.focal_tversky_weight = focal_tversky_weight
        self.smooth = smooth

    def forward(self, logits, targets):

        # Weighted Cross Entropy provides voxel-level class supervision.
        ce_loss = self.ce(logits, targets.long())

        # Convert logits into class probabilities.
        probabilities = torch.softmax(logits, dim=1)

        # Convert targets into one-hot representation.
        targets_one_hot = F.one_hot(
            targets.long(),
            num_classes=logits.shape[1]
        )

        targets_one_hot = targets_one_hot.permute(
            0, 4, 1, 2, 3
        ).float()

        # Calculate TP, FP and FN for each class.
        dimensions = (0, 2, 3, 4)

        true_positive = torch.sum(
            probabilities * targets_one_hot,
            dim=dimensions
        )

        false_positive = torch.sum(
            probabilities * (1 - targets_one_hot),
            dim=dimensions
        )

        false_negative = torch.sum(
            (1 - probabilities) * targets_one_hot,
            dim=dimensions
        )

        tversky = (
            true_positive + self.smooth
        ) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )

        # Ignore background class.
        tversky = tversky[1:]

        focal_tversky_loss = (
            1 - tversky
        ) ** self.gamma

        focal_tversky_loss = focal_tversky_loss.mean()

        # Combined objective.
        total_loss = (
            ce_loss
            + self.focal_tversky_weight * focal_tversky_loss
        )

        return total_loss


# ============================================================
# 5. MAIN TRAINING FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("EXPERIMENT 5 - WEIGHTED CE + FOCAL TVERSKY LOSS")
    print("=" * 65)

    print("\nDevice:", DEVICE)
    print("Loss: Weighted Cross Entropy + 0.5 * Focal Tversky")
    print("Class weights: [0.25, 1.0, 3.0, 5.0]")

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        torch.cuda.reset_peak_memory_stats()

    # Reproducibility.
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(42)


    # ========================================================
    # 6. DATASETS
    # ========================================================

    print("\nLoading training dataset...")

    train_dataset = KidneyDataset(
        data_dir=DATA_DIR,
        split_file=TRAIN_CSV,
        patches_per_epoch=PATCHES_PER_EPOCH,
        patch_size=PATCH_SIZE
    )

    print("\nLoading validation patient information...")

    # The validation function reads VAL_CSV directly
    # and evaluates complete patient volumes.
    # This dataset is not needed for validation.


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )


    # ========================================================
    # 7. MODEL
    # ========================================================

    model = UNet3D(
        in_channels=1,
        num_classes=4
    ).to(DEVICE)

    print("\nModel parameters:",
          sum(p.numel() for p in model.parameters()))


    # ========================================================
    # 8. OPTIMIZER AND LOSS
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = CombinedLoss(
        class_weights=(0.25, 1.0, 3.0, 5.0),
        alpha=0.3,
        beta=0.7,
        gamma=1.33,
        focal_tversky_weight=0.5
    ).to(DEVICE)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )


    # ========================================================
    # 9. TRAINING HISTORY
    # ========================================================

    best_dice = -1.0

    with open(
        HISTORY_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_kidney_dice",
            "val_tumor_dice",
            "val_cyst_dice",
            "val_mean_dice"
        ])


    # ========================================================
    # 10. TRAINING LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 65)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 65)

        # ---------------- TRAIN ----------------

        model.train()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            scaler=scaler,
            max_batches=MAX_TRAIN_BATCHES
        )

        print(
            f"\nTraining loss: {train_loss:.5f}"
        )


        # ---------------- VALIDATION ----------------

        model.eval()

        with torch.no_grad():

            val_results = validate_model(
                model=model,
                val_csv=VAL_CSV,
                data_dir=DATA_DIR,
                device=DEVICE,
                max_patients=MAX_VAL_PATIENTS
            )

        kidney_dice = val_results[1]
        tumor_dice = val_results[2]
        cyst_dice = val_results[3]
        mean_dice = val_results["mean"]


        # ---------------- RESULTS ----------------

        print("\nEPOCH SUMMARY")
        print("-" * 45)

        print(f"Epoch:       {epoch}")
        print(f"Training loss: {train_loss:.5f}")
        print(f"Kidney Dice: {kidney_dice:.4f}")
        print(f"Tumor Dice:  {tumor_dice:.4f}")
        print(f"Cyst Dice:   {cyst_dice:.4f}")
        print(f"Mean Dice:   {mean_dice:.4f}")


        # ---------------- SAVE HISTORY ----------------

        with open(
            HISTORY_FILE,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch,
                train_loss,
                kidney_dice,
                tumor_dice,
                cyst_dice,
                mean_dice
            ])


        # ---------------- CHECKPOINT ----------------

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),

            "train_loss": train_loss,
            "val_dice": mean_dice,
            "best_dice": max(best_dice, mean_dice),

            "loss": "WeightedCrossEntropy + FocalTversky",
            "class_weights": [0.25, 1.0, 3.0, 5.0],
            "focal_tversky_weight": 0.5,

            "alpha": 0.3,
            "beta": 0.7,
            "gamma": 1.33,

            "class_probabilities": CLASS_PROBABILITIES,
            "patch_size": PATCH_SIZE
        }

        if mean_dice > best_dice:

            best_dice = mean_dice

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print("\nNew best model saved!")

        torch.save(
            checkpoint,
            LATEST_CHECKPOINT
        )

        print("Latest checkpoint saved.")


    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    if DEVICE.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(
            "\nPeak GPU memory:",
            round(peak_memory, 3),
            "GB"
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT 5 COMPLETED")
    print("=" * 65)

    print("Best validation Dice:", best_dice)
    print("Best model:", BEST_CHECKPOINT)
    print("Latest model:", LATEST_CHECKPOINT)
    print("Training history:", HISTORY_FILE)


if __name__ == "__main__":
    main()
