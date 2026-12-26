# Pupillary distance from one photo

[![tests](https://github.com/463drs/face-measurements/actions/workflows/tests.yml/badge.svg)](https://github.com/463drs/face-measurements/actions/workflows/tests.yml)

Glasses are made to fit the pupillary distance (PD), the distance between the pupils in millimetres. This project
measures it from a single frontal face photo, with no ruler or card in the frame. The scale comes from the eye itself:
the visible iris is about 11.7 mm wide on average and varies little between adults.

![A synthetic face with the measured pupil distance, and both irises with the fitted circles](docs/images/how_it_works.jpg)

*A synthetic face from the test set. Green dots are the iris edge found on the photo, the circle is fitted to them.
Its diameter turns pixels into millimetres.*

## Results

| Test set | Photos | Measured | Mean error | Largest error |
|---|---:|---:|---:|---:|
| Synthetic, ideal conditions | 30 | 27 | **0.58 mm** | 2.08 mm |
| Synthetic, varied like phone photos | 49 | 41 | **0.68 mm** | 3.39 mm |
| Columbia Gaze, real people, no glasses | 32 | 31 | 2.25 mm * | 4.83 mm * |

Errors are absolute and cover the measured photos only; the rest were rejected with a reason.

\* Columbia has no true PD. These are differences from a PD computed from the camera distance and focal length, which is
itself uncertain by 3-6%, or 2-4 mm.

![Measured PD against the reference on synthetic faces and on Columbia Gaze](docs/images/results.png)

The landmark network alone (blue) gives nearly the same PD to everyone, because it sees the iris at only about 13 px.
Measuring the iris edge on the full-size photo (orange) fixes that: on the varied synthetic photos the mean error drops
from 4.47 to 0.68 mm.

### Synthetic faces: how accurate is the algorithm?

3D faces rendered in Blender, so the true PD is known exactly. In the varied series the distance, head turn, camera,
light, background, hair, blur, noise and JPEG quality all change at once.

![Ten synthetic photos with the true and the measured PD](docs/images/synthetic_examples.jpg)

*Eight measured photos, evenly spaced from the smallest error to the largest, and two rejected ones.*

- 39 of the 41 measured photos are within 1.5 mm.
- Blur, noise, white balance and JPEG at these levels hardly matter: 0.66 mm before adding them, 0.68 mm after.
- The largest error, 3.39 mm, comes from a bright iris rim that makes both irises look 5% smaller. No check catches this yet.
- In the ideal series all 3 rejected faces have dark skin and the same eyelash model. The cause is not known yet.

How the faces are made and what they do not show: [data/synthetic/README.md](data/synthetic/README.md).

### Columbia Gaze: does it hold on real people?

Photos of 56 people taken from 2 m, at five head angles. Two people are left out because of a different focal length.

- **Frontal, no glasses:** 31 of 32 people are measured, 27 of them within 6% of the camera reference. The median is
  3.6% lower than the reference, which is within its uncertainty.
- **Turned heads:** all photos at 30° are rejected, and 100 of 108 at 15°. The limit is 10°.
- **Glasses:** not detected yet. 20 of 22 frontal photos with glasses are still measured, with a mean difference of
  3.47 mm.

The reference uses the same pupil points as the pipeline, so this test checks the scale, not the pupil positions. The
rejection limits were also chosen on these photos.

## How it works

1. **Find the face** with YuNet on a downscaled copy.
2. **Place 478 landmarks**, iris included, with the Face Mesh V2 network in ONNX Runtime.
3. **Check the head pose** and reject the photo if the head is turned too far.
4. **Measure the iris** on the full-size photo: find its edge along rays and fit a circle.
5. **Convert to millimetres** using the 11.7 mm iris, and correct for the remaining head turn.
6. **Check the result:** iris size in pixels, agreement between the two eyes, plausible adult PD.

Both networks are pretrained; nothing is trained here. The reasons behind each choice are in
[docs/decisions.md](docs/decisions.md).

## Limitations

- **Iris size varies** by about 0.5 mm between people, or roughly 4% of the PD. The synthetic faces all have an 11.7 mm
  iris, so their errors do not include this.
- **Eyes turn inward** when looking at a close camera, which makes the PD smaller. This is not corrected yet, and the
  synthetic eyes look straight ahead.
- **Not checked yet:** glasses, blur, closed eyes and gaze direction.
- **Not tested yet** on real phone photos with a PD measured by an optician.

Planned: the checks above, correction for close distance, separate far, near and monocular PD, and an uncertainty for
each result.

## Setup

```bash
# 1. The package, as an editable install
pip install -e .
# 2. Model weights into models/, checksum-verified
python -m scripts.download_models
# 3. Convert Face Mesh to ONNX, in a separate environment with tf2onnx
python scripts/export_facemesh_onnx.py
```

## Usage

```python
import cv2
from facemeasure import build_detector, build_landmark_model, build_selector, load_config, measure_pd

cfg = load_config("columbia_facemesh")
detector = build_detector(cfg.detector)
selector = build_selector(cfg.target_selector)
landmark_model = build_landmark_model(cfg.landmark_model)

image = cv2.cvtColor(cv2.imread("photo.jpg"), cv2.COLOR_BGR2RGB)
result = measure_pd(image, detector, selector, landmark_model)
if result.pd_mm is not None:
    print(f"PD {result.pd_mm:.1f} mm")
else:
    print(f"Rejected: {result.reject_reason} ({result.detail})")
```

## Reproduce the results

**Columbia Gaze.** Download the [dataset](https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/) and move its core
folder into `data/raw/`, then:

```bash
python -m scripts.prepare_columbia
python -m scripts.evaluate_columbia
```

**Synthetic faces.** Rendering needs Blender with MPFB, see [data/synthetic/README.md](data/synthetic/README.md):

```bash
python -m scripts.synthetic.generate clean
python -m scripts.synthetic.generate mixed
python -m scripts.synthetic.evaluate clean
python -m scripts.synthetic.evaluate mixed
python -m scripts.synthetic.evaluate mixed --renders    # before blur, noise and JPEG
```

`python -m scripts.readme_figures` redraws the images on this page. The step-by-step analysis is in
[notebooks/](notebooks/).
