Single-photo pupillary distance (PD) estimation for online eyewear fitting.

Estimates binocular and monocular pupillary distance in millimetres from one frontal face photo taken with a phone. The metric scale comes from the human iris diameter (~11.7 mm). The project is a measurement pipeline built on pretrained face landmarks, with no model training.

Pipeline:

    1. Face detection.
    2. Early rejection before landmarks: image quality, single face, minimum face size, not cropped.
    3. Landmarks, including iris (MediaPipe Face Landmarker).
    4. Early rejection after landmarks: pose, eye state, gaze, eyeglasses, iris resolution and asymmetry.
    5. Normalisation by pupil centres.
    6. Metric scale from iris diameter.
    7. Correction for eye convergence.
    8. Far PD, near PD, monocular PD, each with an uncertainty estimate.
    9. Plausibility check of the result: adult PD range, camera distance.

Used datasets:
- 300W for first-time calibration
- Columbia Gaze Data set as ground truth for PD metrics

## Setup

```bash
# 1. PyTorch first, matching your hardware (see https://pytorch.org/get-started/locally/), e.g. CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# 2. The `facemeasure` package with the FAN landmark model, as an editable install:
pip install -e ".[landmarks]"
# 3. Model weights into models/ (checksum-verified):
python -m scripts.download_models


# (optional) Columbia Gaze Data set
Can be downloaded from https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/
Move core folder into data/raw
python -m scripts.prepare_ColumbiaGaze
# (optional) 300W test set into data/raw/300W_FIXED, then convert it to data/processed/300w.parquet:
pip install -e ".[data]"
python -m scripts.download_300w
python -m scripts.prepare_300w
```
