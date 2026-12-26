# Synthetic faces

3D faces rendered in Blender, so the true PD and iris size are known exactly. `SERIES/truth.csv` is in git: one row per
image with all face parameters and the truth. `SERIES/images/` and `SERIES/renders/` are not in git and are made from
that table.

| Series | Faces | What it is |
|---|---|---|
| `clean` | 30 | Frontal, 1 m, one light setup, grey background, no noise or compression: the best case |
| `mixed` | 49 | Everything varies at once, like phone photos |

```bash
python -m scripts.synthetic.generate clean    # render the missing images, about 15-20 s per face on a GTX 1080 Ti
python -m scripts.synthetic.evaluate clean    # -> data/processed/synthetic_clean.csv
```

Results: `notebooks/03_synthetic_clean.ipynb`, `notebooks/04_synthetic_mixed.ipynb`.

## What varies in `mixed`

The face itself is the one `clean` has under the same seed. Everything below is random and stored in `truth.csv`:

| What | Range |
|---|---|
| Distance | 25-120 cm, half of the photos closer than 50 cm |
| Head turn | yaw and pitch ± 5° (standard deviation), roll ± 4° |
| Camera | 22-30 mm equivalent up close, up to 52 mm from 60 cm; photos of 3 to 12 megapixels |
| Position in the frame | up to 8% of the width off the centre |
| Hair, clothes | 6 hairstyles or none, 11 outfits; hairstyles that cover an eye are left out |
| Background and light | 8 panoramas in any rotation, plus a light of random side, size, brightness and colour |
| Exposure | from -1 to +0.7 stops off the automatic one |
| Blur, noise | 0-2 px, 0-15 brightness levels, mostly weak |
| White balance, JPEG | ± 8%, quality 40-97 |

Blender writes `renders/`; blur, noise, white balance and JPEG are added afterwards and give `images/`. The geometry is
the same in both, so `evaluate mixed --renders` shows how much of the error these four add.

The eyes look along the camera axis and stay parallel at any distance: eye convergence is left out on purpose.

## How the truth is measured

Not with our pipeline. Everything except the eyes is hidden and the iris is made to glow, so it is a bright disc seen
through the cornea. An orthographic camera, where a pixel is always 0.05 mm, gives `pd_mm` (distance between the disc
centres) and `iris_mm` (diameter, adjusted to 11.7 ± 0.02 mm for every face). The photo camera gives the same discs
in photo pixels: the `iris_*_px` columns. `r` / `l` are the subject's sides. The eyes look straight ahead, in parallel.

Shape columns (`head_width` ... `nose_tip`) are MakeHuman slider values; `race` is the name of the MakeHuman preset.

## What it does not show

The accuracy on real people. The iris is always 11.7 mm here, while real ones vary by about 0.5 mm, its edge is sharper
than a real one, and the skin is simpler. `mixed` also has no glasses, no closed eyes and no phone
processing such as HDR or face smoothing.

## Blender setup

Made with Blender 5.3.1 and MPFB 2.0.18; other versions may give slightly different faces, `generate` warns about it.

1. Install Blender and, in Preferences > Get Extensions, the MPFB extension. An NVIDIA GPU with OptiX is expected.
   Blender is looked up in `$BLENDER`, `PATH` and the default Steam folder.
2. Download the system assets of MakeHuman (CC0), then load them:

```bash
curl -O https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip
blender -b -P scripts/synthetic/install_assets.py -- makehuman_system_assets_cc0.zip
```
