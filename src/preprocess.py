"""
Step 1: Preprocess images — detect face, crop eye region, extract conjunctiva/skin ROI.
Run: python src/preprocess.py
"""
import os
import cv2
import numpy as np
from pathlib import Path

# Paths (edit these to match your data folder names)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = DATA_DIR / "processed"
# Expect subfolders: data/anaemic/, data/non_anaemic/ (or train/ from a dataset)


def get_face_detector():
    """Load OpenCV Haar cascade for face detection."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def get_eye_detector():
    """Load OpenCV Haar cascade for eye detection."""
    cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
    return cv2.CascadeClassifier(cascade_path)


def detect_face_and_eyes(image: np.ndarray, face_cascade, eye_cascade):
    """
    Returns (face_roi, left_eye_roi, right_eye_roi) or (None, None, None).
    Eye ROIs can be used for conjunctiva/sclera analysis.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
    if len(faces) == 0:
        return None, None, None

    x, y, w, h = faces[0]
    face_roi = image[y : y + h, x : x + w]
    face_gray = gray[y : y + h, x : x + w]

    eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 7, minSize=(30, 30))
    if len(eyes) < 2:
        return face_roi, None, None

    # Sort by x: left eye has smaller x
    eyes = sorted(eyes, key=lambda e: e[0])
    ex1, ey1, ew1, eh1 = eyes[0]
    ex2, ey2, ew2, eh2 = eyes[1]
    left_eye = face_roi[ey1 : ey1 + eh1, ex1 : ex1 + ew1]
    right_eye = face_roi[ey2 : ey2 + eh2, ex2 : ex2 + ew2]
    return face_roi, left_eye, right_eye


def extract_conjunctiva_approx(eye_roi: np.ndarray):
    """
    Rough conjunctiva region: inner part of eye crop (where conjunctiva is visible).
    For real projects, use proper segmentation (e.g. thresholding, contour).
    """
    if eye_roi is None or eye_roi.size == 0:
        return None
    h, w = eye_roi.shape[:2]
    # Inner 50% of the eye crop as a simple ROI
    x1, y1 = int(w * 0.25), int(h * 0.25)
    x2, y2 = int(w * 0.75), int(h * 0.75)
    return eye_roi[y1:y2, x1:x2]


def process_image_path(image_path: Path, face_cascade, eye_cascade):
    """Load image, detect face/eyes, return face ROI and combined eye ROI for analysis."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None, None
    face, left_eye, right_eye = detect_face_and_eyes(img, face_cascade, eye_cascade)
    if face is None:
        return None, None

    # Use left eye conjunctiva approx (or average both)
    conj_l = extract_conjunctiva_approx(left_eye)
    conj_r = extract_conjunctiva_approx(right_eye)
    if conj_l is not None and conj_r is not None:
        conj_combined = np.hstack([conj_l, conj_r])
    else:
        conj_combined = conj_l if conj_l is not None else conj_r
    return face, conj_combined


def main():
    face_cascade = get_face_detector()
    eye_cascade = get_eye_detector()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for subdir in ["anaemic", "non_anaemic"]:
        src_dir = DATA_DIR / subdir
        if not src_dir.exists():
            print(f"Skip (folder not found): {src_dir}")
            continue
        out_sub = OUTPUT_DIR / subdir
        out_sub.mkdir(parents=True, exist_ok=True)
        count = 0
        for path in src_dir.glob("*.*"):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            face, conj = process_image_path(path, face_cascade, eye_cascade)
            if face is not None:
                out_name = path.stem + "_face.jpg"
                cv2.imwrite(str(out_sub / out_name), face)
            if conj is not None:
                out_name = path.stem + "_conj.jpg"
                cv2.imwrite(str(out_sub / out_name), conj)
                count += 1
        print(f"Processed {count} images from {subdir}")

    print("Preprocessing done. Output in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
