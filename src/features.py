"""
Step 2: Extract colour/texture features from conjunctiva or face ROI.
Pallor = less red, lower saturation → we use mean RGB and simple stats.
"""
import cv2
import numpy as np
from pathlib import Path


def compute_color_features(roi: np.ndarray):
    """
    Compute features that may indicate pallor (anaemia):
    - Mean R, G, B (pallor → lower R, sometimes different G/B ratio)
    - Mean in LAB: L=lightness, A=green-red, B=blue-yellow
    - Std of colour (homogeneity)
    Returns a flat dict of feature name -> value.
    """
    if roi is None or roi.size == 0:
        return None
    # Resize to fixed size for consistency
    roi = cv2.resize(roi, (64, 64))
    b, g, r = cv2.split(roi)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    features = {}
    for name, ch in [("R", r), ("G", g), ("B", b), ("L", l_ch), ("A", a_ch), ("B_lab", b_ch)]:
        features[f"mean_{name}"] = float(np.mean(ch))
        features[f"std_{name}"] = float(np.std(ch))
    # Red ratio (pallor often = low R relative to G,B)
    features["R_ratio"] = float(np.mean(r)) / (1 + np.mean(g) + np.mean(b))
    return features


def extract_features_from_path(image_path: Path, use_face: bool = False):
    """
    Load image and compute feature dict.
    use_face: if True, use full image as ROI; else assume it's already conjunctiva/eye crop.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    return compute_color_features(img)


def extract_features_from_folder(folder: Path, label: int, use_face: bool = False):
    """
    folder: path to folder of images (e.g. data/processed/anaemic).
    label: 1 = anaemic, 0 = non_anaemic.
    Returns list of (feature_dict, label).
    """
    rows = []
    for path in folder.glob("*.*"):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        feats = extract_features_from_path(path, use_face=use_face)
        if feats is not None:
            rows.append((feats, label))
    return rows
