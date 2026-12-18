# -*- coding: utf-8 -*-
# ALL-IN-ONE single-case preprocessing + habitat + radiomics pipeline

import json
import pickle
from pathlib import Path
import numpy as np
import SimpleITK as sitk

TARGET_SPACING = (1.0, 1.0, 1.0)

def image_info(img):
    return {
        "size": tuple(int(x) for x in img.GetSize()),
        "spacing": tuple(float(x) for x in img.GetSpacing()),
        "origin": tuple(float(x) for x in img.GetOrigin()),
        "direction": tuple(float(x) for x in img.GetDirection()),
    }

def read_inputs(t2_path, t1c_path, dwi_path, mask_path):
    t2 = sitk.ReadImage(str(t2_path), sitk.sitkFloat32)
    t1c = sitk.ReadImage(str(t1c_path), sitk.sitkFloat32)
    dwi = sitk.ReadImage(str(dwi_path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path))
    return t2, t1c, dwi, mask

def check_inputs(t2, t1c, dwi, mask, min_mask_voxels=10):
    errors, warnings = [], []
    images = {"T2": t2, "T1C": t1c, "DWI": dwi, "MASK": mask}
    geometry = {k: image_info(v) for k, v in images.items()}

    for name, img in images.items():
        if img.GetDimension() != 3:
            errors.append(f"{name} is not 3D.")
        if any(sp <= 0 for sp in img.GetSpacing()):
            errors.append(f"{name} has invalid spacing.")

    for name, img in {"T2": t2, "T1C": t1c, "DWI": dwi}.items():
        arr = sitk.GetArrayViewFromImage(img)
        if not np.isfinite(arr).all():
            errors.append(f"{name} contains NaN or Inf.")

    mask_arr = sitk.GetArrayViewFromImage(mask)
    if not np.isfinite(mask_arr).all():
        errors.append("MASK contains NaN or Inf.")

    mask_voxels = int((mask_arr > 0).sum())
    if mask_voxels == 0:
        errors.append("Tumor mask is empty.")
    elif mask_voxels < min_mask_voxels:
        warnings.append(f"Tumor mask contains only {mask_voxels} positive voxels.")

    # Since inputs are required to be registered to T2 space, we expect compatible
    # direction/origin. Small numerical deviations are tolerated.
    t2_origin = np.asarray(t2.GetOrigin(), dtype=float)
    t2_direction = np.asarray(t2.GetDirection(), dtype=float)

    for name, img in {"T1C": t1c, "DWI": dwi, "MASK": mask}.items():
        origin_delta = float(np.linalg.norm(np.asarray(img.GetOrigin()) - t2_origin))
        direction_delta = float(np.max(np.abs(np.asarray(img.GetDirection()) - t2_direction)))
        if origin_delta > 5.0:
            warnings.append(f"{name} origin differs from T2 by {origin_delta:.2f} mm.")
        if direction_delta > 1e-3:
            warnings.append(f"{name} direction matrix differs from T2.")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "mask_voxels": mask_voxels,
        "geometry": geometry,
    }

def n4_correct_image(image):
    image = sitk.Cast(image, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    return corrector.Execute(image, mask)

def make_1mm_reference_from_t2(t2):
    old_size = t2.GetSize()
    old_spacing = t2.GetSpacing()
    new_size = [
        int(round(old_size[i] * old_spacing[i] / TARGET_SPACING[i]))
        for i in range(3)
    ]
    ref = sitk.Image(new_size, sitk.sitkFloat32)
    ref.SetSpacing(TARGET_SPACING)
    ref.SetOrigin(t2.GetOrigin())
    ref.SetDirection(t2.GetDirection())
    return ref

def resample_to_reference(image, reference, is_mask=False):
    if is_mask:
        image = sitk.Cast(image > 0, sitk.sitkUInt8)
        interp = sitk.sitkNearestNeighbor
        pixel_type = sitk.sitkUInt8
    else:
        image = sitk.Cast(image, sitk.sitkFloat32)
        interp = sitk.sitkLinear
        pixel_type = sitk.sitkFloat32

    return sitk.Resample(
        image,
        reference,
        sitk.Transform(),
        interp,
        0.0,
        pixel_type
    )

def preprocess_single_case(t2_path, t1c_path, dwi_path, mask_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t2, t1c, dwi, mask = read_inputs(t2_path, t1c_path, dwi_path, mask_path)

    qc = check_inputs(t2, t1c, dwi, mask)
    (output_dir / "input_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    if not qc["passed"]:
        raise ValueError("Input QC failed:\n- " + "\n- ".join(qc["errors"]))

    # N4 correction: T2WI and T1C only
    t2_n4 = n4_correct_image(t2)
    t1c_n4 = n4_correct_image(t1c)
    dwi_raw = sitk.Cast(dwi, sitk.sitkFloat32)

    # One common 1-mm grid derived from T2
    reference = make_1mm_reference_from_t2(t2_n4)

    t2_1mm = resample_to_reference(t2_n4, reference, is_mask=False)
    t1c_1mm = resample_to_reference(t1c_n4, reference, is_mask=False)
    dwi_1mm = resample_to_reference(dwi_raw, reference, is_mask=False)
    mask_1mm = resample_to_reference(mask, reference, is_mask=True)

    outputs = {
        "T2": output_dir / "T2_N4_1mm.nii.gz",
        "T1C": output_dir / "T1C_N4_1mm.nii.gz",
        "DWI": output_dir / "DWI_1mm.nii.gz",
        "MASK": output_dir / "mask_1mm.nii.gz",
    }

    sitk.WriteImage(t2_1mm, str(outputs["T2"]))
    sitk.WriteImage(t1c_1mm, str(outputs["T1C"]))
    sitk.WriteImage(dwi_1mm, str(outputs["DWI"]))
    sitk.WriteImage(mask_1mm, str(outputs["MASK"]))

    post_mask_voxels = int((sitk.GetArrayViewFromImage(mask_1mm) > 0).sum())
    if post_mask_voxels == 0:
        raise ValueError("Tumor mask became empty after resampling.")

    result = {
        "passed": True,
        "output_paths": {k: str(v) for k, v in outputs.items()},
        "post_resample_mask_voxels": post_mask_voxels,
        "post_resample_geometry": {k: image_info(sitk.ReadImage(str(v))) for k, v in outputs.items()},
    }

    (output_dir / "preprocess_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return result


# Habitat + radiomics section
# Single-case habitat generation + PyRadiomics extraction.
#
# IMPORTANT:
# This module intentionally follows the uploaded FINAL engineering scripts:
#   - Voxel_map.py
#   - habitat_predict(1).py
#   - feature_extract(3).py
#
# It therefore uses 15 habitat-clustering inputs:
#   5 voxel maps x 3 MRI modalities
#   localMean, localVar, gradMag, localEntropy, LoG
#
# The zscore image is generated because the original voxel-map code uses it
# as the basis for the five derived maps, but zscore itself is NOT passed to
# the frozen K-means model because the uploaded habitat_model.pkl expects
# 15 input features.
#
# Expected preprocessed inputs:
#   T2_N4_1mm.nii.gz
#   T1C_N4_1mm.nii.gz
#   DWI_1mm.nii.gz
#   mask_1mm.nii.gz
#
# Outputs:
#   voxel_maps/{T1C,T2,DWI}/...
#   H1_mask.nii.gz
#   H2_mask.nii.gz
#   habitat_fraction.json
#   radiomics_features.csv


import json
from pathlib import Path
import threading

import joblib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from scipy.ndimage import uniform_filter
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import ball
from skimage.util import img_as_ubyte
from radiomics import featureextractor


# ============================================================
# Definitions copied from the uploaded engineering scripts
# ============================================================

MODALITIES = ["T1C", "T2", "DWI"]

INPUT_FILES = {
    "T1C": "T1C_N4_1mm.nii.gz",
    "T2": "T2_N4_1mm.nii.gz",
    "DWI": "DWI_1mm.nii.gz",
}

HABITAT_FEATURE_FILES = [
    "localMean_win5.nii.gz",
    "localVar_win5.nii.gz",
    "gradMag.nii.gz",
    "localEntropy_r2.nii.gz",
    "LoG_sigma2.0.nii.gz",
]

PARAMS = {
    "binWidth": 5,
    "normalize": True,
    "normalizeScale": 100,
    "removeOutliers": 3,
    "voxelArrayShift": 300,
}

IMAGE_TYPES = ["Original", "Wavelet", "LoG"]

FEATURE_CLASSES = [
    "shape",
    "firstorder",
    "glcm",
    "glrlm",
    "glszm",
    "gldm",
    "ngtdm",
]

_TLS = threading.local()


# ============================================================
# Basic IO helpers
# ============================================================

def write_like(ref_img, arr_zyx, out_path, dtype=sitk.sitkFloat32):
    out = sitk.GetImageFromArray(arr_zyx)
    out.CopyInformation(ref_img)
    out = sitk.Cast(out, dtype)
    sitk.WriteImage(out, str(out_path))


def array_to_sitk_like(arr, ref_img):
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref_img)
    return img


def save_labelmap(arr, ref_img, output):
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.CopyInformation(ref_img)
    sitk.WriteImage(img, str(output))


# ============================================================
# Voxel map generation
# ============================================================

def robust_zscore_in_mask(img_arr, mask):
    vals = img_arr[mask]
    if vals.size == 0:
        raise ValueError("Tumor mask contains no valid voxels.")

    med = np.median(vals)
    q1, q3 = np.percentile(vals, [25, 75])
    iqr = max(q3 - q1, 1e-6)

    z = (img_arr - med) / iqr
    return z.astype(np.float32)


def local_mean_var(img, win=5):
    size = (win, win, win)
    mean = uniform_filter(img, size=size, mode="nearest")
    mean2 = uniform_filter(img * img, size=size, mode="nearest")
    var = np.maximum(mean2 - mean * mean, 0)
    return mean.astype(np.float32), var.astype(np.float32)


def grad_magnitude_sitk(img_ref, mask_arr):
    gm = sitk.GradientMagnitude(img_ref)
    gm_arr = sitk.GetArrayFromImage(gm).astype(np.float32)
    gm_arr[~mask_arr] = 0
    return gm_arr


def local_entropy_map(img_z, mask, radius=2):
    vals = img_z[mask]
    if vals.size == 0:
        raise ValueError("Tumor mask is empty.")

    vmin, vmax = np.percentile(vals, [1, 99])
    vmax = max(vmax, vmin + 1e-6)

    scaled = (img_z - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0, 1)
    img_u8 = img_as_ubyte(scaled)

    ent = rank_entropy(img_u8, footprint=ball(radius)).astype(np.float32)
    ent[~mask] = 0
    return ent


def log_sigma2_sitk(img_ref, mask_arr, sigma=2.0):
    log_img = sitk.LaplacianRecursiveGaussian(img_ref, sigma)
    log_arr = sitk.GetArrayFromImage(log_img).astype(np.float32)
    log_arr[~mask_arr] = 0
    return log_arr


def generate_voxelmaps_for_image(image_path, mask_path, output_dir,
                                  win=5, ent_radius=2, log_sigma=2.0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_ref = sitk.ReadImage(str(image_path))
    img_arr = sitk.GetArrayFromImage(img_ref).astype(np.float32)

    mask_ref = sitk.ReadImage(str(mask_path))
    mask_arr = sitk.GetArrayFromImage(mask_ref) > 0

    if img_arr.shape != mask_arr.shape:
        raise ValueError(
            f"Shape mismatch: image {img_arr.shape} vs mask {mask_arr.shape}"
        )

    img_z = robust_zscore_in_mask(img_arr, mask_arr)
    img_z[~mask_arr] = 0
    img_z_sitk = array_to_sitk_like(img_z, img_ref)

    mean_map, var_map = local_mean_var(img_z, win)
    mean_map[~mask_arr] = 0
    var_map[~mask_arr] = 0

    grad_map = grad_magnitude_sitk(img_z_sitk, mask_arr)
    ent_map = local_entropy_map(img_z, mask_arr, ent_radius)
    log_map = log_sigma2_sitk(img_z_sitk, mask_arr, log_sigma)

    paths = {
        "zscore": output_dir / "zscore.nii.gz",
        "localMean": output_dir / f"localMean_win{win}.nii.gz",
        "localVar": output_dir / f"localVar_win{win}.nii.gz",
        "gradMag": output_dir / "gradMag.nii.gz",
        "localEntropy": output_dir / f"localEntropy_r{ent_radius}.nii.gz",
        "LoG": output_dir / f"LoG_sigma{log_sigma:.1f}.nii.gz",
    }

    write_like(img_ref, img_z, paths["zscore"])
    write_like(img_ref, mean_map, paths["localMean"])
    write_like(img_ref, var_map, paths["localVar"])
    write_like(img_ref, grad_map, paths["gradMag"])
    write_like(img_ref, ent_map, paths["localEntropy"])
    write_like(img_ref, log_map, paths["LoG"])

    return paths


def generate_all_voxelmaps(preprocessed_dir, voxelmap_root):
    preprocessed_dir = Path(preprocessed_dir)
    voxelmap_root = Path(voxelmap_root)

    mask_path = preprocessed_dir / "mask_1mm.nii.gz"
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    outputs = {}
    for modality in MODALITIES:
        image_path = preprocessed_dir / INPUT_FILES[modality]
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        outputs[modality] = generate_voxelmaps_for_image(
            image_path=image_path,
            mask_path=mask_path,
            output_dir=voxelmap_root / modality,
        )

    return outputs


# ============================================================
# Habitat prediction
# ============================================================

def build_habitat_feature_matrix(voxelmap_root, mask_path):
    voxelmap_root = Path(voxelmap_root)

    features = []
    ref_img = None

    for modality in MODALITIES:
        for feature_file in HABITAT_FEATURE_FILES:
            path = voxelmap_root / modality / feature_file
            img = sitk.ReadImage(str(path))
            arr = sitk.GetArrayFromImage(img)
            features.append(arr)

            if ref_img is None:
                ref_img = img

    mask_img = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(mask_img) > 0

    stack = np.stack(features, axis=-1)
    if stack.shape[:3] != mask.shape:
        raise ValueError(
            f"Voxel-map stack shape {stack.shape[:3]} != mask shape {mask.shape}"
        )

    X = stack[mask]
    coords = np.argwhere(mask)

    return X, coords, mask, ref_img


def generate_habitat_masks(preprocessed_dir, voxelmap_root,
                           habitat_model_path, output_dir):
    preprocessed_dir = Path(preprocessed_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(str(habitat_model_path))
    scaler = model["scaler"]
    kmeans = model["kmeans"]

    expected = getattr(scaler, "n_features_in_", None)
    if expected is not None and expected != 15:
        raise ValueError(
            f"Frozen habitat scaler expects {expected} features, "
            f"but this uploaded pipeline provides 15."
        )

    X, coords, mask, ref_img = build_habitat_feature_matrix(
        voxelmap_root=voxelmap_root,
        mask_path=preprocessed_dir / "mask_1mm.nii.gz",
    )

    labels = kmeans.predict(scaler.transform(X))

    H1 = np.zeros(mask.shape, dtype=np.uint8)
    H2 = np.zeros(mask.shape, dtype=np.uint8)

    for c, label in zip(coords, labels):
        if label == 0:
            H1[tuple(c)] = 1
        else:
            H2[tuple(c)] = 1

    h1_path = output_dir / "H1_mask.nii.gz"
    h2_path = output_dir / "H2_mask.nii.gz"
    save_labelmap(H1, ref_img, h1_path)
    save_labelmap(H2, ref_img, h2_path)

    total = int(H1.sum() + H2.sum())
    if total == 0:
        raise ValueError("No tumor voxels were assigned to habitats.")

    fraction = {
        "H1_voxel": int(H1.sum()),
        "H2_voxel": int(H2.sum()),
        "H1_ratio": float(H1.sum() / total),
        "H2_ratio": float(H2.sum() / total),
        "habitat_input_features": int(X.shape[1]),
    }

    (output_dir / "habitat_fraction.json").write_text(
        json.dumps(fraction, indent=2),
        encoding="utf-8",
    )

    return {
        "H1_mask": str(h1_path),
        "H2_mask": str(h2_path),
        "fraction": fraction,
    }


# ============================================================
# PyRadiomics
# ============================================================

def get_extractor():
    if not hasattr(_TLS, "extractor"):
        ext = featureextractor.RadiomicsFeatureExtractor(**PARAMS)

        for image_type in IMAGE_TYPES:
            ext.enableImageTypeByName(image_type)

        for feature_class in FEATURE_CLASSES:
            ext.enableFeatureClassByName(feature_class)

        _TLS.extractor = ext

    return _TLS.extractor


def extract_single_case_radiomics(preprocessed_dir, habitat_dir, output_csv):
    preprocessed_dir = Path(preprocessed_dir)
    habitat_dir = Path(habitat_dir)
    output_csv = Path(output_csv)

    extractor = get_extractor()

    regions = {
        "WT": preprocessed_dir / "mask_1mm.nii.gz",
        "H1": habitat_dir / "H1_mask.nii.gz",
        "H2": habitat_dir / "H2_mask.nii.gz",
    }

    result = {}

    for region, mask_path in regions.items():
        mask = sitk.ReadImage(str(mask_path))
        mask_array = sitk.GetArrayFromImage(mask)

        if mask_array.sum() == 0:
            raise ValueError(f"{region} mask is empty.")

        for modality in MODALITIES:
            image_path = preprocessed_dir / INPUT_FILES[modality]

            features = extractor.execute(
                str(image_path),
                mask
            )

            for key, value in features.items():
                if key.startswith("diagnostics"):
                    continue

                try:
                    value = float(value)
                except Exception:
                    pass

                result[f"{region}_{modality}_{key}"] = value

    df = pd.DataFrame([result])
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    return {
        "feature_count": int(df.shape[1]),
        "feature_csv": str(output_csv),
        "features": result,
    }


# ============================================================
# End-to-end wrapper for this stage
# ============================================================

def run_habitat_and_radiomics(preprocessed_dir, habitat_model_path, output_root):
    preprocessed_dir = Path(preprocessed_dir)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    voxelmap_root = output_root / "voxel_maps"
    habitat_dir = output_root / "habitat"

    generate_all_voxelmaps(
        preprocessed_dir=preprocessed_dir,
        voxelmap_root=voxelmap_root,
    )

    habitat_result = generate_habitat_masks(
        preprocessed_dir=preprocessed_dir,
        voxelmap_root=voxelmap_root,
        habitat_model_path=habitat_model_path,
        output_dir=habitat_dir,
    )

    radiomics_result = extract_single_case_radiomics(
        preprocessed_dir=preprocessed_dir,
        habitat_dir=habitat_dir,
        output_csv=output_root / "radiomics_features.csv",
    )

    result = {
        "habitat": habitat_result,
        "radiomics": {
            "feature_count": radiomics_result["feature_count"],
            "feature_csv": radiomics_result["feature_csv"],
        },
    }

    (output_root / "stage2_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    return result



# ============================================================
# Full single-case pipeline
# ============================================================

def run_full_single_case(
    t2_path,
    t1c_path,
    dwi_path,
    mask_path,
    habitat_model_path,
    output_root
):
    """
    One-command pipeline:
      1) QC
      2) N4 on T2/T1C
      3) 1 mm isotropic resampling
      4) voxel-map generation
      5) frozen habitat prediction
      6) H1/H2 generation
      7) PyRadiomics extraction for WT/H1/H2
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    preprocess_dir = output_root / "preprocessed"
    habitat_radiomics_dir = output_root / "habitat_radiomics"

    preprocess_result = preprocess_single_case(
        t2_path=t2_path,
        t1c_path=t1c_path,
        dwi_path=dwi_path,
        mask_path=mask_path,
        output_dir=preprocess_dir,
    )

    stage2_result = run_habitat_and_radiomics(
        preprocessed_dir=preprocess_dir,
        habitat_model_path=habitat_model_path,
        output_root=habitat_radiomics_dir,
    )

    result = {
        "status": "success",
        "preprocessing": preprocess_result,
        "habitat_and_radiomics": stage2_result,
    }

    (output_root / "full_pipeline_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return result



# ============================================================
# Frozen HF / WT model prediction
# ============================================================

def load_radiomics_model_bundle(model_path):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Radiomics model not found: {model_path}")

    bundle = joblib.load(str(model_path))

    required = {
        "imputer",
        "scaler",
        "variance",
        "selected_features",
        "model",
    }

    if not isinstance(bundle, dict):
        raise TypeError(f"{model_path.name} is not a dictionary-style model bundle.")

    missing = required - set(bundle.keys())
    if missing:
        raise KeyError(
            f"{model_path.name} is missing required objects: {sorted(missing)}"
        )

    if not hasattr(bundle["imputer"], "feature_names_in_"):
        raise AttributeError(
            f"{model_path.name}: saved imputer has no feature_names_in_."
        )

    return bundle


def predict_probability_from_feature_dict(feature_dict, bundle, model_name):
    """
    Strictly reproduce the saved training preprocessing:
        raw feature order
        -> saved imputer
        -> saved scaler
        -> saved variance filter
        -> saved selected-feature order
        -> predict_proba
    """
    imputer = bundle["imputer"]
    scaler = bundle["scaler"]
    variance = bundle["variance"]
    selected_features = list(bundle["selected_features"])
    classifier = bundle["model"]

    raw_features = list(imputer.feature_names_in_)

    missing_raw = [f for f in raw_features if f not in feature_dict]
    if missing_raw:
        raise ValueError(
            f"{model_name}: extracted radiomics table is missing "
            f"{len(missing_raw)} raw features required by the frozen model. "
            f"Examples: {missing_raw[:20]}"
        )

    # Single-row DataFrame preserves the exact training-time feature names/order.
    X_raw = pd.DataFrame(
        [[feature_dict[f] for f in raw_features]],
        columns=raw_features,
    )

    X_raw = X_raw.apply(pd.to_numeric, errors="coerce")

    # IMPORTANT: no fitting/re-fitting here.
    X = imputer.transform(X_raw)
    X = scaler.transform(X)
    X = variance.transform(X)

    variance_features = np.asarray(raw_features)[variance.get_support()]
    X = pd.DataFrame(X, columns=variance_features)

    missing_selected = [
        f for f in selected_features
        if f not in X.columns
    ]
    if missing_selected:
        raise ValueError(
            f"{model_name}: selected features are missing after variance filtering: "
            f"{missing_selected}"
        )

    X_final = X[selected_features].copy()

    expected_n = getattr(classifier, "n_features_in_", X_final.shape[1])
    if X_final.shape[1] != expected_n:
        raise ValueError(
            f"{model_name}: classifier expects {expected_n} final features "
            f"but {X_final.shape[1]} were prepared."
        )

    probability = float(classifier.predict_proba(X_final)[0, 1])

    return {
        "probability": probability,
        "classification_threshold": 0.5,
        "classification": int(probability >= 0.5),
        "raw_feature_number": int(len(raw_features)),
        "post_variance_feature_number": int(len(variance_features)),
        "selected_feature_number": int(len(selected_features)),
    }


def predict_hf_wt_from_radiomics(
    radiomics_feature_csv,
    hf_model_path,
    wt_model_path,
):
    radiomics_feature_csv = Path(radiomics_feature_csv)
    if not radiomics_feature_csv.exists():
        raise FileNotFoundError(radiomics_feature_csv)

    df = pd.read_csv(radiomics_feature_csv)
    if len(df) != 1:
        raise ValueError(
            f"Expected exactly one case in {radiomics_feature_csv}, found {len(df)}."
        )

    feature_dict = df.iloc[0].to_dict()

    hf_bundle = load_radiomics_model_bundle(hf_model_path)
    wt_bundle = load_radiomics_model_bundle(wt_model_path)

    hf = predict_probability_from_feature_dict(
        feature_dict,
        hf_bundle,
        model_name="HF",
    )

    wt = predict_probability_from_feature_dict(
        feature_dict,
        wt_bundle,
        model_name="WT",
    )

    return {
        "HF": hf,
        "WT": wt,
    }


# ============================================================
# Complete MRI -> HF/WT probability pipeline
# ============================================================

def run_complete_radiomics_prediction(
    t2_path,
    t1c_path,
    dwi_path,
    mask_path,
    habitat_model_path,
    hf_model_path,
    wt_model_path,
    output_root,
):
    """
    Full frozen single-case pipeline:

      uploaded registered T2/T1C/DWI/mask
        -> QC
        -> N4 on T2/T1C only
        -> common T2-derived 1x1x1 mm grid
        -> voxel maps
        -> frozen habitat scaler + KMeans
        -> H1/H2
        -> WT/H1/H2 PyRadiomics
        -> frozen HF preprocessing/classifier
        -> frozen WT preprocessing/classifier
        -> HF and WT probabilities
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Run the already-validated preprocessing + habitat + feature extraction.
    stage_result = run_full_single_case(
        t2_path=t2_path,
        t1c_path=t1c_path,
        dwi_path=dwi_path,
        mask_path=mask_path,
        habitat_model_path=habitat_model_path,
        output_root=output_root,
    )

    radiomics_csv = (
        output_root
        / "habitat_radiomics"
        / "radiomics_features.csv"
    )

    predictions = predict_hf_wt_from_radiomics(
        radiomics_feature_csv=radiomics_csv,
        hf_model_path=hf_model_path,
        wt_model_path=wt_model_path,
    )

    final_result = {
        "status": "success",
        "predicted_probability_of_pathological_cervical_LNM": {
            "HF_radiomics": predictions["HF"]["probability"],
            "WT_radiomics": predictions["WT"]["probability"],
        },
        "threshold_0_5_classification": {
            "HF_radiomics": predictions["HF"]["classification"],
            "WT_radiomics": predictions["WT"]["classification"],
        },
        "model_details": predictions,
        "pipeline": stage_result,
    }

    # User-friendly compact table.
    pd.DataFrame(
        [
            {
                "model": "HF radiomics",
                "probability": predictions["HF"]["probability"],
                "classification_threshold": 0.5,
                "classification": predictions["HF"]["classification"],
            },
            {
                "model": "WT radiomics",
                "probability": predictions["WT"]["probability"],
                "classification_threshold": 0.5,
                "classification": predictions["WT"]["classification"],
            },
        ]
    ).to_csv(
        output_root / "radiomics_prediction.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (output_root / "final_prediction.json").write_text(
        json.dumps(final_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return final_result



# ============================================================
# Clinical + Combined model prediction
# ============================================================

CLINICAL_VARIABLES = [
    "MRI_report",
    "Type_bin",
    "T_stage_bin",
    "Differentiation_bin",
]

COMBINED_VARIABLES = [
    "MRI_report",
    "Type_bin",
    "T_stage_bin",
    "Differentiation_bin",
    "Radiomic_score",
]


def recode_single_case_clinical(
    type_value,
    t_stage,
    mri_report,
    pathological_differentiation,
):
    """
    Exact coding used in the uploaded clinical/combined validation scripts:

    Type:
        1 = glottic -> 0
        2 = supraglottic -> 1
        3 = subglottic -> 1

    T stage:
        1-2 -> 0
        3-4 -> 1

    Pathological differentiation:
        1-3 -> 0
        4-5 -> 1

    MRI_report:
        0 = MRI node-negative
        1 = MRI node-positive
    """
    type_map = {1: 0, 2: 1, 3: 1}
    t_stage_map = {1: 0, 2: 0, 3: 1, 4: 1}
    differentiation_map = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}

    try:
        type_value = int(type_value)
        t_stage = int(t_stage)
        mri_report = int(mri_report)
        pathological_differentiation = int(pathological_differentiation)
    except Exception as e:
        raise ValueError("Clinical inputs must be integer-coded values.") from e

    if type_value not in type_map:
        raise ValueError("Type must be 1 (glottic), 2 (supraglottic), or 3 (subglottic).")
    if t_stage not in t_stage_map:
        raise ValueError("T_stage must be 1, 2, 3, or 4.")
    if mri_report not in (0, 1):
        raise ValueError("MRI_report must be 0 (negative) or 1 (positive).")
    if pathological_differentiation not in differentiation_map:
        raise ValueError("pathological_differentiation must be 1, 2, 3, 4, or 5.")

    return {
        "MRI_report": mri_report,
        "Type_bin": type_map[type_value],
        "T_stage_bin": t_stage_map[t_stage],
        "Differentiation_bin": differentiation_map[pathological_differentiation],
        "raw": {
            "Type": type_value,
            "T_stage": t_stage,
            "MRI_report": mri_report,
            "pathological_differentiation": pathological_differentiation,
        },
    }


def load_plain_sklearn_model(model_path, expected_features, model_name):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"{model_name} model not found: {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    if hasattr(model, "n_features_in_"):
        if int(model.n_features_in_) != len(expected_features):
            raise ValueError(
                f"{model_name} model expects {model.n_features_in_} features, "
                f"but {len(expected_features)} are configured."
            )

    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
        if model_features != list(expected_features):
            raise ValueError(
                f"{model_name} model feature names/order mismatch.\n"
                f"Model: {model_features}\n"
                f"Expected: {list(expected_features)}"
            )

    return model


def predict_clinical_and_combined(
    clinical_model_path,
    combined_model_path,
    type_value,
    t_stage,
    mri_report,
    pathological_differentiation,
    hf_probability,
):
    clinical = recode_single_case_clinical(
        type_value=type_value,
        t_stage=t_stage,
        mri_report=mri_report,
        pathological_differentiation=pathological_differentiation,
    )

    clinical_model = load_plain_sklearn_model(
        clinical_model_path,
        CLINICAL_VARIABLES,
        "Clinical",
    )

    combined_model = load_plain_sklearn_model(
        combined_model_path,
        COMBINED_VARIABLES,
        "Combined",
    )

    clinical_row = pd.DataFrame(
        [[
            clinical["MRI_report"],
            clinical["Type_bin"],
            clinical["T_stage_bin"],
            clinical["Differentiation_bin"],
        ]],
        columns=CLINICAL_VARIABLES,
    )

    clinical_probability = float(
        clinical_model.predict_proba(clinical_row)[0, 1]
    )

    # IMPORTANT:
    # Radiomic_score in the combined model is the HF radiomics probability.
    combined_row = clinical_row.copy()
    combined_row["Radiomic_score"] = float(hf_probability)
    combined_row = combined_row[COMBINED_VARIABLES]

    combined_probability = float(
        combined_model.predict_proba(combined_row)[0, 1]
    )

    return {
        "clinical_probability": clinical_probability,
        "combined_probability": combined_probability,
        "clinical_input": clinical,
        "radiomic_score_used_for_combined": float(hf_probability),
    }


# ============================================================
# FINAL ALL-IN-ONE PIPELINE
# ============================================================

def run_all_models_single_case(
    t2_path,
    t1c_path,
    dwi_path,
    mask_path,
    habitat_model_path,
    hf_model_path,
    wt_model_path,
    clinical_model_path,
    combined_model_path,
    type_value,
    t_stage,
    mri_report,
    pathological_differentiation,
    output_root,
):
    """
    Complete frozen prediction pipeline for one patient.

    Inputs:
        4 registered NIfTI files
        5 frozen model files
        4 clinical variables

    Outputs:
        HF radiomics probability
        WT radiomics probability
        Clinical probability
        Combined probability
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. MRI preprocessing + habitats + radiomics + HF/WT prediction
    radiomics_result = run_complete_radiomics_prediction(
        t2_path=t2_path,
        t1c_path=t1c_path,
        dwi_path=dwi_path,
        mask_path=mask_path,
        habitat_model_path=habitat_model_path,
        hf_model_path=hf_model_path,
        wt_model_path=wt_model_path,
        output_root=output_root,
    )

    hf_probability = float(
        radiomics_result[
            "predicted_probability_of_pathological_cervical_LNM"
        ]["HF_radiomics"]
    )

    wt_probability = float(
        radiomics_result[
            "predicted_probability_of_pathological_cervical_LNM"
        ]["WT_radiomics"]
    )

    # 2. Clinical and combined prediction
    clinical_result = predict_clinical_and_combined(
        clinical_model_path=clinical_model_path,
        combined_model_path=combined_model_path,
        type_value=type_value,
        t_stage=t_stage,
        mri_report=mri_report,
        pathological_differentiation=pathological_differentiation,
        hf_probability=hf_probability,
    )

    final = {
        "status": "success",
        "predicted_probability_of_pathological_cervical_LNM": {
            "HF_radiomics": hf_probability,
            "WT_radiomics": wt_probability,
            "Clinical": clinical_result["clinical_probability"],
            "Combined": clinical_result["combined_probability"],
        },
        "threshold_0_5_classification": {
            "HF_radiomics": int(hf_probability >= 0.5),
            "WT_radiomics": int(wt_probability >= 0.5),
            "Clinical": int(clinical_result["clinical_probability"] >= 0.5),
            "Combined": int(clinical_result["combined_probability"] >= 0.5),
        },
        "clinical_input": clinical_result["clinical_input"],
        "combined_model_radiomic_score": clinical_result[
            "radiomic_score_used_for_combined"
        ],
    }

    pd.DataFrame(
        [
            {
                "model": "HF radiomics",
                "probability": hf_probability,
                "threshold": 0.5,
                "classification": int(hf_probability >= 0.5),
            },
            {
                "model": "WT radiomics",
                "probability": wt_probability,
                "threshold": 0.5,
                "classification": int(wt_probability >= 0.5),
            },
            {
                "model": "Clinical",
                "probability": clinical_result["clinical_probability"],
                "threshold": 0.5,
                "classification": int(clinical_result["clinical_probability"] >= 0.5),
            },
            {
                "model": "Combined",
                "probability": clinical_result["combined_probability"],
                "threshold": 0.5,
                "classification": int(clinical_result["combined_probability"] >= 0.5),
            },
        ]
    ).to_csv(
        output_root / "all_model_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (output_root / "all_model_predictions.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return final


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Complete LSCC single-case prediction: "
            "4 registered NIfTI files + 4 clinical variables -> 4 model probabilities."
        )
    )

    # Four NIfTI files
    parser.add_argument("--t2", required=True)
    parser.add_argument("--t1c", required=True)
    parser.add_argument("--dwi", required=True)
    parser.add_argument("--mask", required=True)

    # Five frozen models
    parser.add_argument("--habitat-model", required=True)
    parser.add_argument("--hf-model", required=True)
    parser.add_argument("--wt-model", required=True)
    parser.add_argument("--clinical-model", required=True)
    parser.add_argument("--combined-model", required=True)

    # Four clinical variables
    parser.add_argument("--type", required=True, type=int,
                        choices=[1, 2, 3],
                        help="1=glottic, 2=supraglottic, 3=subglottic")
    parser.add_argument("--t-stage", required=True, type=int,
                        choices=[1, 2, 3, 4])
    parser.add_argument("--mri-report", required=True, type=int,
                        choices=[0, 1],
                        help="0=MRI node-negative, 1=MRI node-positive")
    parser.add_argument("--differentiation", required=True, type=int,
                        choices=[1, 2, 3, 4, 5],
                        help="Pathological differentiation grade 1-5")

    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    result = run_all_models_single_case(
        t2_path=args.t2,
        t1c_path=args.t1c,
        dwi_path=args.dwi,
        mask_path=args.mask,
        habitat_model_path=args.habitat_model,
        hf_model_path=args.hf_model,
        wt_model_path=args.wt_model,
        clinical_model_path=args.clinical_model,
        combined_model_path=args.combined_model,
        type_value=args.type,
        t_stage=args.t_stage,
        mri_report=args.mri_report,
        pathological_differentiation=args.differentiation,
        output_root=args.output,
    )

    probs = result["predicted_probability_of_pathological_cervical_LNM"]

    print("\n========================================")
    print("ALL MODEL PREDICTIONS")
    print("========================================")
    print(f"HF radiomics : {probs['HF_radiomics']:.6f}")
    print(f"WT radiomics : {probs['WT_radiomics']:.6f}")
    print(f"Clinical     : {probs['Clinical']:.6f}")
    print(f"Combined     : {probs['Combined']:.6f}")
    print("========================================")
