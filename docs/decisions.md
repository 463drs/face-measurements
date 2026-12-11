# Decisions

Short log of pipeline decisions, newest last. Values are checked against the code and config at the time
of writing; "pending" means decided but not applied yet. Experiments for the archived FAN / 300W work
(scripts, saved outputs; all 300W numbers are on `data/processed/300w.parquet`, 599 images) live in tag
`archive/landmarks`; there is nothing under `scripts/experiments/` on main.


## 2026-11-23: 300W GT is 1-based: subtract 1 px in prepare_300w.py (applied 2026-11-27)
- Why: 300W `.pts` follow the Matlab 1-based convention; our pixel centers are 0-based, so stored GT sat +1 px right/down.
- Evidence: first 50 images (all selected), crop 200/195: mean NME 6.46% → 5.99% with GT − 1; bias without jaw (x, y) −1.70 / −1.51 → −0.76 / −0.58 % of inter-ocular distance. Same direction at 200/165 (7.43% → 6.90%).
- Applied: parquet regenerated (all 599 samples exactly −1 px, `coordinates` attribute added); rerun with GT as stored, max_side 1280, reproduces 5.99% mean / 5.47% median at 200/195.
- Source: `scripts/experiments/bias_exp.py`, output before the fix `scripts/experiments/results/bias50.txt`.
- Superseded 2026-12-11: FAN, 300W and ibug68 measurements removed, archived in tag `archive/landmarks`.

## 2026-11-23: FAN crop_scale 200/195 instead of 200/165 with YuNet boxes
- Why: 200/165 is the package's setting for YuNet boxes, but with our YuNet boxes the 195 crop is more accurate.
- Evidence: first 50 images, GT 1-based: mean NME 5.99% (195) vs 6.90% (165), median 5.47% vs 6.20%; GT as stored: 6.46% vs 7.43%.
- Source: `scripts/experiments/bias_exp.py`, output before the GT fix `scripts/experiments/results/bias50.txt`.
- Superseded 2026-12-11: FAN, 300W and ibug68 measurements removed, archived in tag `archive/landmarks`.

## 2026-12-07: First face measurements, in IPD units (`facemeasure/measurements.py`)
- What: `mouth_width`, `nose_width`, `eye_r_width`, `eye_l_width`, `inner_canthal_distance`; Euclidean distances between named ibug68 points in the normalized frame (`normalize_landmarks`). A missing point gives NaN for that measurement.
- IPD = distance between the eye-contour centers (mean of 36–41 / 42–47); ibug68 has no pupils, so this is not the anatomical interpupillary distance.
- Mouth width uses the outer corners (48–54), not the inner ones (60–64).
- `nose_width` is approximate: ibug68 has no alar points, and 31/35 are the lower nostril edges, so it underestimates the true alar width.
- Coupling: each eye center lies roughly midway between its corners, so IPD ≈ ICD + mean eye width (mean 300W shape: 0.53 + 0.46). In IPD units, ICD and eye widths are not independent. IPD stays the only reference anyway: outer canthal distance has the same coupling (ex–ex = ICD + 2·eye width) and face width is too noisy. A future "eye spacing" feature would be ICD / eye width.
- Reference values on the mean 300W shape: mouth 0.94, nose 0.55, eyes 0.46 / 0.46, ICD 0.53 (`tests/test_measurements.py`).
- Superseded 2026-12-11: FAN, 300W and ibug68 measurements removed, archived in tag `archive/landmarks`.

## 2026-12-11: Refocus on single-photo PD estimation; landmark-benchmark code archived
- What: the project now estimates binocular and monocular pupillary distance (mm) from one
  frontal photo, with the metric scale taken from the iris diameter (11.7 mm).
- Why: ibug68 has no pupils or iris contour (see 2026-12-07), so neither PD nor a metric
  scale can be computed from FAN output.
- Changes: MediaPipe Face Landmarker replaces FAN (iris centres 468/473, horizontal iris
  edges 469/471 and 474/476, nose midline 168/6/197/195/5/4); dependency and pinned model
  added, adapter pending. YuNet detector and the largest_face selector stay. The parquet
  dataset layer, 300W scripts, experiments and ibug68 measurements are removed.
- Archived: tag `archive/landmarks` (code only; data and weights not included, see the
  tag message).

## 2026-12-11: Columbia Gaze as evaluation set; scale reference from camera geometry (pending)
- Data: frontal gaze-locked images `*_0P_0V_0H.jpg`, one per subject. Subjects wearing
  eyeglasses (hand-written list) are excluded from scale evaluation and used to test
  eyeglasses rejection. Non-frontal poses (±15°, ±30°) are used for the yaw threshold.
- EXIF: Canon EOS Rebel T3i, EF-S 18-135 mm; FocalLength 85 mm on 5748 of 5880 images
  (others 75 / 79 / 100 mm, excluded); FocalPlaneXResolution 5728.18 px/in →
  f_px ≈ 19170; subject distance 2 m (dataset spec).
- Reference: PD_geom = PD_px × 2000 / f_px. PD_px is shared with the iris-based estimate,
  so the comparison tests the iris-based scale only, not pupil localisation.
- Limits: absolute reference bias ±3–6% (sensor width 22.3 mm nominal vs 23.0 mm implied
  by EXIF, focus breathing at 2 m, exact eye-to-camera distance). EXIF focal length is
  quantised to zoom-encoder steps, so zoom drift between sessions cannot be ruled out;
  the between-subject spread is an upper bound on the per-subject error.
- Pending: `scripts/prepare_columbia.py` and the manifest.

## 2026-12-11: Detection on a downscaled copy, measurement on a full-resolution crop (pending)
- Why: with max_side 640 a 5184 px Columbia image is scaled by ~0.12 and the iris shrinks
  from ~110 px to ~13 px; 1 px of edge error is then ~7% of the scale.
- What: YuNet keeps max_side 640; the face box is mapped back to original coordinates,
  cropped with a margin and passed to MediaPipe; all pixel measurements (PD_px, iris
  diameter) are made in original coordinates.
- Note: MediaPipe resizes the face to its own fixed input internally, so full resolution
  only pays off with sub-pixel iris-edge refinement on the original image (not planned yet).

## 2026-12-11: Normalisation by pupil centres instead of eye-contour centres
- Why: the eye-contour centroid differs from the pupil under averted gaze and asymmetric
  lids; PD requires pupil centres.
- Applied: `normalize_landmarks` takes the two reference keys as parameters, defaulting to
  `pupil_r` / `pupil_l`.
- Pending: MediaPipe mapping 468 → `pupil_r`, 473 → `pupil_l` (subject's right/left).
  One image so far puts 468 on the image's left, i.e. the subject's right; confirm on
  several Columbia frontal images before relying on it.
- Consequence: in the normalised frame the unit length is PD_px, so
  PD_mm = 11.7 / iris_diameter_normalised.

## 2026-12-11: OpenCV: opencv-contrib-python instead of opencv-python
- Why: `mediapipe==1.3.0` depends on `opencv-contrib-python`. Both packages install into `cv2/` and break each other: after installing both, uninstalling `opencv-python` left a `cv2` without `__version__`.
- Evidence: YuNet (`score_threshold` 0.6, `max_side` 640) on 20 images (300W, first 20): identical detections with `opencv-python` and `opencv-contrib-python` 5.1.0.95; 216 detections, max difference 0.0 in boxes and scores.
- Applied: `pyproject.toml` depends on `opencv-contrib-python==5.1.0.95` only, next to `mediapipe==1.3.0`.

## Open questions
- **Multi-scale YuNet** (scales `[1.0, 0.5]`): retrying at half size when nothing passes 0.6 recovered 3 of the 5 failures (00534, 00242, 00357) at scores 0.78–0.90; 00101 and 00413 still fail. Not implemented (evidence in tag `archive/landmarks`).
- ~~**Tune crop_scale on a separate set**~~ (300W train subsets: LFPW / HELEN / AFW trainsets) instead of the test images it is evaluated on. Closed 2026-12-11: FAN, 300W and ibug68 measurements removed, archived in tag `archive/landmarks`.
- ~~**Residual upward-left bias**~~ of about −0.8 / −0.6 % of inter-ocular distance (x, y, without jaw) remains with crop 200/195 and 1-based GT (bias50: −0.76 / −0.58; pkg50 variant b: −0.80 / −0.55). Closed 2026-12-11: FAN, 300W and ibug68 measurements removed, archived in tag `archive/landmarks`.
