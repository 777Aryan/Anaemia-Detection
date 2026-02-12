"""
Step 3: Train a simple classifier (Random Forest) on colour features.

Originally this used data/processed/anaemic and data/processed/non_anaemic
after running preprocess.py. Because our current images are already close-up
eyes/conjunctiva (no full faces), face/eye detection may fail and produce
zero processed images.

To keep things simple for your project, we now train DIRECTLY on the images
you placed in data/anaemic and data/non_anaemic.
"""
import json
import pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Add parent so we can import from src
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_features_from_folder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "anemia_classifier.pkl"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.json"


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load features from both classes directly from data/anaemic and data/non_anaemic
    rows_anaemic = extract_features_from_folder(DATA_DIR / "anaemic", label=1)
    rows_non = extract_features_from_folder(DATA_DIR / "non_anaemic", label=0)
    if not rows_anaemic and not rows_non:
        print("No data found. Put images in data/anaemic and data/non_anaemic.")
        return

    rows = rows_anaemic + rows_non
    feature_names = list(rows[0][0].keys())  # assume same keys for all
    X = np.array([[r[0][k] for k in feature_names] for r in rows])
    y = np.array([r[1] for r in rows])

    # If you have VERY few samples (<5), we can't sensibly split
    # and will report training metrics only. Otherwise, always do a real split.
    if len(rows) < 5:
        X_train, X_test, y_train, y_test = X, X, y, y
        print("Very small dataset: using same data for train and test.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=42,
            stratify=y,
        )

    clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    clf.fit(X_train, y_train)

    # Cross-validation if enough samples
    if len(X) >= 20:
        scores = cross_val_score(clf, X, y, cv=min(5, len(X)//2))
        print("CV accuracy: %.2f +/- %.2f" % (scores.mean(), scores.std()))

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\nAccuracy: %.2f%%" % (acc * 100.0))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["non_anaemic", "anaemic"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(feature_names, f, indent=2)
    print("\nModel saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
