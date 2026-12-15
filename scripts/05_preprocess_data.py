import nibabel as nib
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path(
    r"C:\dev\kits23-main\kits23-main\dataset"
)

OUTPUT_DIR = Path(
    r"C:\dev\kits23-main\kits23-main\preprocessed"
)

CT_MIN = -1024.0
CT_MAX = 3071.0

# Set True to skip cases already processed
SKIP_EXISTING = True


# ==========================================
# CT PREPROCESSING
# ==========================================

def preprocess_ct(image):

    # Clip extreme intensity values
    image = np.clip(image, CT_MIN, CT_MAX)

    # Normalize to [0, 1]
    image = (image - CT_MIN) / (CT_MAX - CT_MIN)

    return image.astype(np.float32)


# ==========================================
# MASK VALIDATION
# ==========================================

def validate_mask(mask):

    labels = np.unique(mask)

    expected_labels = {0, 1, 2, 3}

    unexpected = set(labels.tolist()) - expected_labels

    if unexpected:
        raise ValueError(
            f"Unexpected segmentation labels: {unexpected}"
        )

    return labels


# ==========================================
# PROCESS ONE PATIENT
# ==========================================

def process_patient(patient_dir):

    patient_id = patient_dir.name

    image_path = patient_dir / "imaging.nii.gz"
    mask_path = patient_dir / "segmentation.nii.gz"

    output_patient_dir = OUTPUT_DIR / patient_id

    output_patient_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_image_path = (
        output_patient_dir / "imaging_preprocessed.nii.gz"
    )

    output_mask_path = (
        output_patient_dir / "segmentation.nii.gz"
    )

    if SKIP_EXISTING:
        if output_image_path.exists() and output_mask_path.exists():
            return "skipped"

    # Load original image and segmentation
    image_nii = nib.load(str(image_path))
    mask_nii = nib.load(str(mask_path))

    image = image_nii.get_fdata(dtype=np.float32)
    mask = np.asanyarray(mask_nii.dataobj)

    # Check compatibility
    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch in {patient_id}"
        )

    if not np.allclose(
        image_nii.affine,
        mask_nii.affine,
        atol=1e-5
    ):
        raise ValueError(
            f"Affine mismatch in {patient_id}"
        )

    # Validate segmentation labels
    validate_mask(mask)

    # Preprocess CT
    image_processed = preprocess_ct(image)

    # Save processed CT with original spatial metadata
    image_header = image_nii.header.copy()
    image_header.set_data_dtype(np.float32)
    image_header.set_slope_inter(1.0, 0.0)

    processed_image_nii = nib.Nifti1Image(
        image_processed,
        image_nii.affine,
        image_header
    )

    processed_image_nii.set_qform(
        image_nii.get_qform(),
        code=int(image_nii.header["qform_code"])
    )

    processed_image_nii.set_sform(
        image_nii.get_sform(),
        code=int(image_nii.header["sform_code"])
    )

    nib.save(
        processed_image_nii,
        str(output_image_path)
    )

    # Save original segmentation labels unchanged
    mask_header = mask_nii.header.copy()

    processed_mask_nii = nib.Nifti1Image(
        mask.astype(np.uint8),
        mask_nii.affine,
        mask_header
    )

    processed_mask_nii.set_qform(
        mask_nii.get_qform(),
        code=int(mask_nii.header["qform_code"])
    )

    processed_mask_nii.set_sform(
        mask_nii.get_sform(),
        code=int(mask_nii.header["sform_code"])
    )

    nib.save(
        processed_mask_nii,
        str(output_mask_path)
    )

    return "processed"


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    patient_dirs = sorted([
        p for p in DATASET_DIR.glob("case_*")
        if p.is_dir()
        and (p / "imaging.nii.gz").exists()
        and (p / "segmentation.nii.gz").exists()
    ])

    print("=" * 55)
    print("KiTS23 PREPROCESSING")
    print("=" * 55)

    print("Patients found:", len(patient_dirs))
    print("Clipping range:", CT_MIN, "to", CT_MAX)
    print("Normalization: [0, 1]")
    print("Output:", OUTPUT_DIR)

    processed = 0
    skipped = 0
    failed = 0

    for patient_dir in tqdm(patient_dirs):

        try:

            status = process_patient(patient_dir)

            if status == "processed":
                processed += 1

            elif status == "skipped":
                skipped += 1

        except Exception as error:

            failed += 1

            print(
                f"\nERROR: {patient_dir.name}: {error}"
            )

    print("\n" + "=" * 55)
    print("PREPROCESSING SUMMARY")
    print("=" * 55)

    print("Total patients:", len(patient_dirs))
    print("Successfully processed:", processed)
    print("Already processed:", skipped)
    print("Failed:", failed)

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
