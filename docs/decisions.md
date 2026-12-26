# Decisions

Pipeline decisions, newest last. "Pending" means decided but not yet in the code.

## Archived (tag `archive/landmarks`)
Until 2026-12-11 the project benchmarked FAN landmarks on 300W. Code, experiments and
details are in the tag. Main findings:
- 300W ground truth is 1-based; subtracting 1 px lowered mean NME from 6.46% to 5.99%.
- With YuNet boxes, FAN crop scale 200/195 beats the package default 200/165 (NME 5.99% vs 6.90%).
- ibug68 has no pupils or iris contour, so it cannot give PD or a metric scale. This led to the refocus below.

## 2026-12-11: Refocus on PD estimation
Binocular and monocular PD in mm from one frontal photo; metric scale from the iris
diameter (11.7 mm). MediaPipe Face Landmarker replaces FAN because it has iris points.
YuNet and the `largest_face` selector stay.

## 2026-12-11: Evaluation on Columbia Gaze (pending)
- Frontal gaze-at-camera images, one per subject. Subjects wearing glasses are excluded and
  used to test glasses rejection; the ±15° / ±30° poses set the yaw threshold.
- Reference scale from camera geometry: EXIF focal length 85 mm (5748 of 5880 images,
  the rest excluded), f_px ≈ 19170, distance 2 m.
- The reference itself is uncertain by ±3–6%, and zoom drift between sessions cannot be
  ruled out, so the between-subject spread is an upper bound on the error.

## 2026-12-11: Detect on a downscaled copy, measure at full resolution (pending)
At max_side 640 the iris shrinks to ~13 px, where 1 px of edge error is ~7% of the scale.
YuNet runs on the downscaled copy; MediaPipe gets a full-resolution face crop; all pixel
measurements are in original coordinates.

## 2026-12-11: Normalise by pupil centres
Eye-contour centres are not pupils. `normalize_landmarks` now takes the reference keys as
parameters (default `pupil_r` / `pupil_l`). Confirmed on 32 frontal Columbia images:
point 468 is the subject's right pupil, 473 the left.

## 2026-12-11: opencv-contrib-python instead of opencv-python
mediapipe 1.3.0 requires the contrib build, and the two packages overwrite each other in
`cv2/`. YuNet gives identical detections with either build (20 images, max difference 0.0).

## 2026-12-24: Face Mesh weights in ONNX Runtime, no MediaPipe library
The target is a C++ pipeline on ONNX Runtime, and MediaPipe hides its own detector and crop that
C++ would not have. Only its landmark network is kept, converted to ONNX. This replaces the
MediaPipe parts of the 2026-12-11 decisions; opencv-python is back instead of the contrib build.

- Crop: one bilinear `warpAffine` to 256x256, eye line horizontal, side 1.2x the YuNet box, centre
  5% of the box height lower. Tuned to match MediaPipe; on 56 frontal Columbia images pupil distance
  differs by -0.02 ± 0.98%, iris diameter by +0.87 ± 1.80%.
- The iris is only ~13 px at the network input, whatever the photo resolution. If the scale is too
  noisy, refine the iris edge on the original pixels.

## 2026-12-25: Head pose from Face Mesh depth, first rejection limits
`measure_pd` is the single entry point and the reference for the C++ port. A bad photo returns a
reject reason. Limits were chosen on the same Columbia photos they were checked on (54 people, gaze 0),
so they need a second look on phone photos.

- Yaw comes from the 3D line through the outer eye corners and the mouth corners; no solvePnP. At head
  poses 0 / ±15 / ±30° it gives -1.0 ± 2.5, -15.6 ± 2.9 / 13.8 ± 3.4, -27.2 ± 3.3 / 24.5 ± 3.4°.
- Yaw limit 10°: passes all 54 frontal photos, 8 of 108 at 15° and none at 30°. PD is divided by cos(yaw).
- Pitch limit 25° and roll limit 45° are only coarse guards: Columbia has no such poses.
- Iris at least 30 px: on frontal photos downscaled to that size PD changes by at most 0.8% without glasses and
  1.6% with them. Real small photos are noisier than downscaled ones.
- Iris diameters within 5% of each other and PD in 50-80 mm: guards, they reject none of the frontal photos.
- If the iris edge is not found the photo is rejected; the network iris gives a PD 7.5 mm too small.
- Monocular PD is not returned: it shifts by about 0.5 mm per degree of yaw.
- Not checked yet: glasses, blur, closed eyes, gaze direction. Eye convergence is not corrected.

## 2026-12-26: Synthetic faces with exact PD
Columbia has no true PD, so the error of the algorithm itself is measured on faces rendered in Blender (MPFB).
- Git keeps the recipe and the truth (`data/synthetic/SERIES/truth.csv`), not the images.
- First series, `clean`: 30 frontal faces in ideal conditions. The pipeline is off by 0.58 mm on average (max 2.08);
  27 of 30 are measured. The 3 rejected ones share dark skin and the same eyelashes, cause not known yet.
- With the pupils taken from the fitted iris circles instead of the network the mean error is 0.29 mm (max 0.60).
  Pending: check it on Columbia before changing the pipeline.
- Pitch reads about -11° on these faces against -4° on Columbia, so they cannot be used to set the pitch limit.
- Second series, `mixed`: 49 photos where distance, head turn, camera, light, background, hair, blur, noise and JPEG all
  vary at once. Mean error 0.68 mm on the 41 measured, 39 of them within 1.5 mm; blur, noise, white balance and JPEG
  change it by only 0.02 mm.
- The largest error there is 3.39 mm: a bright iris rim makes both irises look 5% smaller, which no check catches.
- 8 of 49 are rejected: 3 for a small iris, 1 for a mismatch, 4 because the edge of a large enough iris was not found.
- On `mixed` the pupils from the fitted circles give 0.48 mm on average (max 2.92).
- Hairstyles that cover an eye are left out: those photos were always rejected and showed nothing new.
