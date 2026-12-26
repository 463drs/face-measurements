Single-photo pupillary distance (PD) estimation for online eyewear fitting.

Estimates binocular and monocular pupillary distance in millimetres from one frontal face photo taken with a phone. The metric scale comes from the human iris diameter (~11.7 mm). The project is a measurement pipeline built on pretrained face landmarks, with no model training.

Pipeline:

    1. Face detection.
    2. Early rejection before landmarks: image quality, single face, minimum face size, not cropped.
    3. Landmarks, including iris (Face Mesh V2 network in ONNX Runtime).
    4. Early rejection after landmarks: pose, eye state, gaze, eyeglasses, iris resolution and asymmetry.
    5. Normalisation by pupil centres.
    6. Metric scale from iris diameter.
    7. Correction for eye convergence.
    8. Far PD, near PD, monocular PD, each with an uncertainty estimate.
    9. Plausibility check of the result: adult PD range, camera distance.

Used datasets:
- Columbia Gaze Data Set as ground truth for PD metrics
- Synthetic faces rendered in Blender with exactly known PD: `data/synthetic/README.md`

## Setup

```bash
# 1. The `facemeasure` package, as an editable install:
pip install -e .
# 2. Model weights into models/ (checksum-verified): YuNet face detector and the Face Mesh source file:
python -m scripts.download_models
# 3. Convert Face Mesh to ONNX in a separate environment: see scripts/export_facemesh_onnx.py
```

Columbia Gaze Data Set, for evaluation:
    - download from https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/ and move its core folder into data/raw/