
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

# Start from the best Experiment 3 model
INITIAL_CHECKPOINT = (
    ROOT / "checkpoints" / "experiment_3" / "best_unet3d.pth"
)

# Keep final-training outputs separate
OUTPUT_DIR = ROOT / "checkpoints" / "final_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = OUTPUT_DIR / "best_unet3d.pth"
LATEST_MODEL_PATH = OUTPUT_DIR / "latest_unet3d.pth"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"
FINAL_RESULTS_PATH = OUTPUT_DIR / "final_validation_results.csv"


# Training settings
EPOCHS = 20
BATCH_SIZE = 1
MAX_TRAIN_BATCHES = 1000

PATCH_SIZE = (32, 96, 96)
PATCHES_PER_EPOCH = 1000
CACHE_SIZE = 1

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-5

CLASS_PROBABILITIES = {
    0: 0.50,
    1: 0.25,
    2: 0.15,
    3: 0.10
}

CLASS_WEIGHTS = [0.25, 1.0, 3.0, 5.0]

# Validate on a small, consistent subset during training
MAX_VAL_PATIENTS = 5
VALIDATE_EVERY = 5

# Evaluate the selected checkpoint on all 98 validation patients
RUN_FULL_VALIDATION = True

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
# 3. LOAD EXISTING U-NET IMPLEMENTATION
# ============================================================

print("\nLoading U-Net implementation...")

if not SCRIPT_09.exists():
    raise FileNotFoundError(f"Missing script: {SCRIPT_09}")

spec = importlib.util.spec_from_file_location(
    "unet3d_module",
    SCRIPT_09
)

unet_module = importlib.util.module_from_spec(spec)
sys.modules["unet3d_module"] = unet_module
spec.loader.exec_module(unet_module)

UNet3D = unet_module.UNet3D
KidneyDataset = unet_module.KidneyDataset
validate_model = unet_module.validate_model

# Configure the imported dataset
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

        self.register_buffer("class_weights", weights)

        self.ce = nn.CrossEntropyLoss(
            weight=self.class_weights
        )

    def forward(self, predictions, targets):

        ce_loss = self.ce(predictions, targets)

        probabilities = torch.softmax(
            predictions.float(),
            dim=1
        )

        targets_onehot = F.one_hot(
            targets,
            num_classes=self.num_classes
        )

        targets_onehot = targets_onehot.permute(
            0, 4, 1, 2, 3
        ).float()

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
    scaler,
    epoch
):

    model.train()
    running_loss = 0.0
    batches_completed = 0

    for batch_idx, (images, masks) in enumerate(loader):

        if batch_idx >= MAX_TRAIN_BATCHES:
            break

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            predictions = model(images)
            loss = criterion(predictions, masks)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        batches_completed += 1

        if (batch_idx + 1) % 50 == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {batch_idx + 1}/{MAX_TRAIN_BATCHES} | "
                f"Loss: {loss.item():.4f}"
            )

        del images, masks, predictions, loss

    if batches_completed == 0:
        raise RuntimeError("No training batches were completed.")

    return running_loss / batches_completed


# ============================================================
# 6. SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scaler,
    train_loss,
    val_dice,
    best_dice
):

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
        path
    )


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("KiTS23 - FINAL U-NET TRAINING")
    print("Experiment 3 Fine-tuning")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nConfiguration:")
    print("Epochs:", EPOCHS)
    print("Batches per epoch:", MAX_TRAIN_BATCHES)
    print("Patch size:", PATCH_SIZE)
    print("Class weights:", CLASS_WEIGHTS)
    print("Learning rate:", LEARNING_RATE)

    if not INITIAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Experiment 3 checkpoint not found:\n"
            f"{INITIAL_CHECKPOINT}"
        )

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

    print("\nLoading Experiment 3 best checkpoint...")

    checkpoint = torch.load(
        INITIAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        "Loaded checkpoint from epoch:",
        checkpoint.get("epoch", "unknown")
    )

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    criterion = WeightedDiceCELoss(
        num_classes=4,
        class_weights=CLASS_WEIGHTS
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Fresh optimizer for this fine-tuning run
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    # --------------------------------------------------------
    # TRAINING HISTORY
    # --------------------------------------------------------

    history = []
    best_dice = -1.0

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 65)
        print(f"FINAL TRAINING - EPOCH {epoch}/{EPOCHS}")
        print("=" * 65)

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # TRAIN
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            epoch=epoch
        )

        # VALIDATE AT REGULAR INTERVALS
        val_dice = None

        should_validate = (
            epoch % VALIDATE_EVERY == 0
            or epoch == EPOCHS
        )

        if should_validate:

            val_dice = validate_model(
                model=model,
                val_csv=VAL_CSV,
                data_dir=DATA_DIR,
                device=DEVICE,
                max_patients=MAX_VAL_PATIENTS
            )

            current_mean_dice = val_dice["mean"]

            if current_mean_dice > best_dice:

                best_dice = current_mean_dice

                save_checkpoint(
                    BEST_MODEL_PATH,
                    epoch,
                    model,
                    optimizer,
                    scaler,
                    train_loss,
                    val_dice,
                    best_dice
                )

                print("\nNew best model saved!")

        # SAVE LATEST AFTER EVERY EPOCH
        save_checkpoint(
            LATEST_MODEL_PATH,
            epoch,
            model,
            optimizer,
            scaler,
            train_loss,
            val_dice,
            best_dice
        )

        # RECORD HISTORY
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_kidney_dice": (
                val_dice[1] if val_dice is not None else ""
            ),
            "val_tumor_dice": (
                val_dice[2] if val_dice is not None else ""
            ),
            "val_cyst_dice": (
                val_dice[3] if val_dice is not None else ""
            ),
            "val_mean_dice": (
                val_dice["mean"] if val_dice is not None else ""
            )
        }

        history.append(row)

        with open(HISTORY_PATH, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=row.keys()
            )
            writer.writeheader()
            writer.writerows(history)

        # EPOCH SUMMARY
        print("\nEpoch summary")
        print("-" * 45)
        print("Epoch:", epoch)
        print("Training loss:", round(train_loss, 5))

        if val_dice is not None:
            print("Kidney Dice:", round(val_dice[1], 5))
            print("Tumor Dice:", round(val_dice[2], 5))
            print("Cyst Dice:", round(val_dice[3], 5))
            print("Mean Dice:", round(val_dice["mean"], 5))
        else:
            print("Validation: scheduled for a later epoch")

        if DEVICE.type == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
            )
            print("Peak GPU memory:", round(peak_memory, 3), "GB")

        print("Latest checkpoint saved.")

    # ========================================================
    # FINAL EVALUATION
    # ========================================================

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    if not BEST_MODEL_PATH.exists():
        raise RuntimeError(
            "No best checkpoint was saved. "
            "Check that validation completed successfully."
        )

    print("\nLoading best final-training checkpoint...")

    best_checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    print("Best checkpoint epoch:", best_checkpoint["epoch"])
    print("Best 5-patient validation Dice:", best_checkpoint["best_dice"])

    # Evaluate the selected checkpoint on all validation patients
    if RUN_FULL_VALIDATION:

        print("\nEvaluating on all validation patients...")

        final_dice = validate_model(
            model=model,
            val_csv=VAL_CSV,
            data_dir=DATA_DIR,
            device=DEVICE,
            max_patients=None
        )

        with open(FINAL_RESULTS_PATH, "w", newline="") as f:

            writer = csv.writer(f)

            writer.writerow(["Class", "Dice"])

            writer.writerow(["Kidney", final_dice[1]])
            writer.writerow(["Tumor", final_dice[2]])
            writer.writerow(["Cyst", final_dice[3]])
            writer.writerow(["Mean", final_dice["mean"]])

        print("\nFull validation results saved:")
        print(FINAL_RESULTS_PATH)

    print("\nBest model:", BEST_MODEL_PATH)
    print("Latest model:", LATEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)

    print("\nFINAL TRAINING FINISHED.")


if __name__ == "__main__":
    main()
