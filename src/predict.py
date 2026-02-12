"""
Step 4: Predict anaemia risk from a new image.

Usage:
    python src/predict.py --image path/to/photo.jpg

NOTE:
- Our model was trained directly on the FULL images in data/anaemic and
  data/non_anaemic (no face/eye detection).
- To keep prediction consistent, we no longer run face detection here.
  We just load the whole image, extract colour features, and predict.
"""
import argparse
import json
import pickle
from pathlib import Path
import sys

import cv2

# So we can import from same package
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import compute_color_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "anemia_classifier.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"


def main():
    parser = argparse.ArgumentParser(description="Predict anaemia risk from an image using colour features")
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument("--model", "-m", default=str(MODEL_PATH), help="Path to trained model .pkl")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print("Model not found. Run train.py first.")
        return
    with open(args.model, "rb") as f:
        clf = pickle.load(f)
    with open(FEATURE_NAMES_PATH) as f:
        feature_names = json.load(f)

    path = Path(args.image)
    if not path.exists():
        print("Image not found:", path)
        return

    # Read the FULL image and use it directly as ROI
    img = cv2.imread(str(path))
    if img is None:
        print("Could not read image.")
        return

    feats = compute_color_features(img)
    if feats is None:
        print("Could not extract features.")
        return
    X = [[feats[k] for k in feature_names]]
    prob = clf.predict_proba(X)[0]
    pred = clf.predict(X)[0]

    # Confidence = model's probability for the predicted class (in %)
    confidence = float(prob[pred]) * 100.0

    label = "anaemic" if pred == 1 else "non-anaemic"
    risk = "Higher risk (anaemic)" if pred == 1 else "Lower risk (non-anaemic)"

    print(f"Predicted: {label}")
    print(f"Confidence: {confidence:.2f}%")
    print("Interpretation:", risk)
    print("Probability [non_anaemic, anaemic]:", prob.round(3).tolist())


if __name__ == "__main__":
    main()
