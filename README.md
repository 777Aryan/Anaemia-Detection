# Early Detection of Anaemia Using Facial/Conjunctival Image Analysis

A college minor project that aims to detect anaemia (low haemoglobin) from facial/conjunctival images using image processing and machine learning — **non-invasive screening** without blood tests.

---

## Why This Works (Clinical Basis)

- **Anaemia** reduces haemoglobin → less oxygen in blood → **paler skin and mucous membranes**.
- The **conjunctiva** (inner eyelid) and **sclera** (white of the eye) show this pallor clearly.
- So we analyse **face/eye images** (especially conjunctiva) to predict anaemia risk.

---

## Project Roadmap

### Phase 1: Setup & Literature (Week 1)
- [ ] Set up Python environment (this repo)
- [ ] Read 2–3 papers on anaemia detection from conjunctival/facial images
- [ ] Note: It’s **image analysis**, not “who is this person” — we detect **pallor**, not identity

### Phase 2: Data (Week 2)
- [ ] Get a dataset. Options:
  - **Eyes-Defy-Anemia** (IEEE DataPort): eye conjunctiva photos
  - **CP-AnemiC** (UTS): conjunctival pallor in children
  - **Mendeley** dataset: search “anemia conjunctiva” on [data.mendeley.com](https://data.mendeley.com)
- [ ] Organise data into folders: `anaemic` / `non_anaemic` (or train/val if one zip)

### Phase 3: Image Processing (Week 3)
- [ ] Use **OpenCV** to:
  - Detect face → crop eye region
  - Segment **conjunctiva** (inner eyelid) or sclera
- [ ] Extract **colour features**: mean RGB, colour in LAB/HSV (pallor = less red, paler)
- [ ] Optional: simple thresholding (e.g. triangle method) on conjunctiva ROI

### Phase 4: Model (Week 4)
- [ ] **Option A – Simple:**  
  Features (colour stats) → **Logistic Regression / Random Forest** (scikit-learn)
- [ ] **Option B – DL:**  
  Conjunctiva/face crops → **CNN** (e.g. small ResNet/VGG) or **Vision Transformer** (if you have GPU and time)
- [ ] Train/validation split, report accuracy, precision, recall

### Phase 5: Demo & Report (Week 5)
- [ ] Simple app: upload image → show “Low / Normal / High risk of anaemia”
- [ ] Write report: problem, method, results, limitations

---

## Repo Structure

```
minor project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── data/                     # Put your dataset here (gitignore it if large)
│   ├── anaemic/
│   └── non_anaemic/
├── src/
│   ├── preprocess.py         # Face/eye detection, conjunctiva extraction
│   ├── features.py           # Colour & texture features
│   ├── train.py              # Train classifier
│   └── predict.py            # Predict on new image
├── models/                   # Saved model weights
├── notebooks/                # Jupyter experiments (optional)
└── report/                   # Your project report / slides
```

---

## Quick Start

1. **Create virtual environment and install deps:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Add data** under `data/anaemic` and `data/non_anaemic` (or use one dataset’s train split).

3. **Run pipeline:**
   - Preprocess: `python src/preprocess.py`
   - Train: `python src/train.py`
   - Predict: `python src/predict.py --image path/to/image.jpg`

---

## References (Start Here)

- **Eyes-Defy-Anemia** dataset: [IEEE DataPort](https://ieee-dataport.org/documents/eyes-defy-anemia)
- **CP-AnemiC** (conjunctival pallor): search “CP-AnemiC conjunctival pallor” for paper/dataset
- **Non-invasive anemia detection** (Vision Transformer): *Nature Scientific Reports* (2025) — search “anemia detection conjunctiva vision transformer”

Good luck with your minor project.
