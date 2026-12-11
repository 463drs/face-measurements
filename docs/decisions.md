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
parameters (default `pupil_r` / `pupil_l`). Pending: confirm on several Columbia images
that MediaPipe point 468 is the subject's right eye.

## 2026-12-11: opencv-contrib-python instead of opencv-python
mediapipe 1.3.0 requires the contrib build, and the two packages overwrite each other in
`cv2/`. YuNet gives identical detections with either build (20 images, max difference 0.0).