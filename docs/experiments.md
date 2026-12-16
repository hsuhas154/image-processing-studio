# Experiments

The studies behind the pipeline's choices. Each one asks a question, runs on all four sensors
(SPOT 6, Pleiades Neo, Landsat 8, Sentinel-2; see [methodology.md](methodology.md#sensors-and-data)),
and writes its tables and figures to `experiments/results/<date>_<time>_<study>/`, where the app's
Experiments page shows them. Every number below comes from those files. The scripts run their
cases in parallel processes, one linear-algebra thread each, and print progress with the time
left.

Satellite data is not part of the repository: [data/README.md](../data/README.md) explains how to
get the four products and cut the tiles the studies use.

## Restoration: which inverse filter, and does it need tuning?

```bash
python scripts/restoration_study.py --seeds 3
```

**Setup.** A 512 x 512 crop of each sensor's tile is the true scene. It is blurred three ways (a
sensor's Gaussian MTF of 0.15 at Nyquist, 9-pixel motion at 30 degrees, defocus of radius 3) by
circular convolution, the model every filter inverts exactly, and white noise is added at a
blurred-signal-to-noise ratio (BSNR) of 50 to 20 dB; three noise seeds per case, 144 cases.
Every method restores every case. "Best" settings are chosen by PSNR against the true scene, so
they are upper bounds that a hand-tuned filter cannot reach in practice; the automatic methods
never see the scene. *Wiener, true spectrum* uses the scene's own spectrum: the ideal, for
reference.

**Results.** PSNR (dB), mean of the four sensors and three seeds:

| Blur | BSNR (dB) | Degraded | Inverse | Inverse, best threshold | Wiener, best K | Wiener, automatic | CLS, automatic | Wiener, true spectrum |
|---|---|---|---|---|---|---|---|---|
| sensor (MTF 0.15) | 50 | 40.8 | 59.6 | 60.5 | 60.4 | 60.1 | 56.4 | 61.8 |
| sensor (MTF 0.15) | 40 | 40.7 | 49.6 | 52.2 | 52.0 | 51.4 | 50.3 | 54.1 |
| sensor (MTF 0.15) | 30 | 40.5 | 39.6 | 45.6 | 44.3 | 44.9 | 44.9 | 47.6 |
| sensor (MTF 0.15) | 20 | 39.0 | 29.6 | 40.4 | 37.1 | 39.7 | 39.9 | 42.1 |
| motion 9 px at 30 deg | 50 | 31.4 | 8.2 | 44.5 | 45.6 | 46.3 | 42.3 | 47.4 |
| motion 9 px at 30 deg | 40 | 31.4 | -1.8 | 39.7 | 40.9 | 41.9 | 40.1 | 42.8 |
| motion 9 px at 30 deg | 30 | 31.4 | -11.8 | 36.1 | 37.1 | 38.0 | 37.1 | 38.9 |
| motion 9 px at 30 deg | 20 | 31.3 | -21.8 | 33.5 | 33.9 | 35.0 | 34.5 | 35.8 |
| defocus radius 3 | 50 | 32.0 | -10.4 | 42.7 | 43.9 | 43.1 | 42.7 | 45.6 |
| defocus radius 3 | 40 | 32.0 | -20.4 | 38.6 | 39.8 | 39.2 | 39.5 | 41.5 |
| defocus radius 3 | 30 | 31.9 | -30.4 | 36.1 | 36.7 | 36.4 | 36.6 | 38.0 |
| defocus radius 3 | 20 | 31.9 | -40.4 | 33.6 | 33.9 | 34.2 | 33.9 | 35.2 |

**Findings.**

* The naive inverse works only where the blur's transfer function has no zeros: for the
  Gaussian MTF it gains 19 dB at 50 dB BSNR. Motion and defocus blur have zeros, where dividing
  amplifies noise without bound, and the result is far worse than the blurred image (down to
  -40 dB).
* **The automatic Wiener filter needs no tuning and is as good as the best hand-picked one.** Its
  noise level is read from the frequencies the blur erased, and the scene's spectrum is fitted
  as a power law. Over the 144 cases it beats the best constant `K` by a median of 0.8 dB (within
  1 dB or better in 87% of cases): a constant noise-to-signal ratio is wrong at most frequencies
  of a natural scene, whose power falls with frequency.
* The ideal Wiener filter, with the scene's true spectrum, is only 1 to 2.5 dB higher still:
  little is left to gain from a better spectrum model.
* Constrained least squares (CLS) is close to automatic Wiener at low BSNR and behind it at high
  BSNR, where its smoothness constraint removes real detail.

This is why stage S3 uses the automatic Wiener filter, and why it still checks that deblurring
helps: on the delivered products it does not (see the pipeline runs below).

## Features: do the MS bands show the PAN's structures?

```bash
python scripts/features_study.py edges
python scripts/features_study.py corners
python scripts/features_study.py hog
python scripts/features_study.py sift
```

**Setup.** On each sensor's tile, every MS band, the true-colour composite and all MS bands
together are compared with the PAN reduced to the same grid (block means over the resolution
ratio). Canny edges (same settings on both, F1 score with one pixel tolerance), the 100 strongest
Harris corners (repeatability within 1.5 pixels), HOG descriptors (cosine similarity) and SIFT
keypoints (matched, then a translation fitted by RANSAC). The composites are made both with Di
Zenzo's multi-band gradient and as the plain mean of red, green and blue.

**Results.** Edge F1 and corner repeatability against the PAN:

| Sensor (PAN range) | Best band, edge F1 | NIR, edge F1 | True colour, edge F1 | Harris repeatability: best / NIR / true colour |
|---|---|---|---|---|
| SPOT 6 (450-745 nm) | red 0.94 | 0.74 | 0.93 | green 0.76 / 0.31 / 0.79 |
| Pleiades Neo (450-800 nm) | red edge 0.90 | 0.78 | 0.74 | red 0.89 / 0.47 / 0.85 |
| Landsat 8 (503-676 nm) | green 0.94 | 0.45 | 0.94 | green 0.89 / 0.05 / 0.91 |
| Sentinel-2 (synthetic PAN: blue, green, red, NIR) | red edge 1 0.80 | 0.54 (10 m) | 0.72 (10 m) | 10 m green 0.85 / 0.31 / 0.88 |

SIFT inlier share (matches consistent with one translation) for the bands outside and inside
the PAN's range:

| Sensor | NIR | Best visible band | All MS bands (Di Zenzo) |
|---|---|---|---|
| SPOT 6 | 0.71 (123 matches) | green 0.94 | 0.94 |
| Pleiades Neo | 0.92 (158 matches) | red 0.89 | 0.95 |
| Landsat 8 | 0.12 (8 matches) | red 0.99 | 0.94 |
| Sentinel-2 | 0.91 (10 m NIR) | 10 m green 0.95 | 0.98 |

**Findings.**

* **A band shows the PAN's structures to the extent that it lies within the PAN's spectral
  range.** Landsat 8's PAN stops at 676 nm: its green and red bands agree almost perfectly, its
  NIR band hardly at all (edge F1 0.45, 5% of corners repeated, SIFT finds no consistent match).
  Pleiades Neo's PAN reaches 800 nm, and its best band is the red edge. Vegetation is the reason:
  dark in visible light and bright in near infrared, it reverses the contrast of every field
  boundary.
* Di Zenzo's gradient and the plain mean give the same true-colour result (F1 within 0.01): red,
  green and blue are so correlated that averaging loses nothing. Across all MS bands Di Zenzo
  helps where the PAN reaches the red edge.
* Corners must be ranked by strength alone. A threshold relative to the strongest corner made
  detectors keep different numbers of corners in each image, which spoiled repeatability.

These findings are why pan-sharpening uses regression gains (a band that does not follow the PAN
gets little of its detail) and why alignment (S4) compares a band with a prediction of itself
rather than with the PAN.

## Co-registration: are the bands where the georeferencing says?

```bash
python scripts/registration_study.py pan-ms
python scripts/registration_study.py cross-sensor
```

**PAN against MS, within each product.** The PAN is carried onto the MS grid through both
georeferencings and compared with each band by phase correlation (refined iteratively) and by
SIFT with RANSAC. What remains is the product's misregistration. Largest reliable shifts, in MS
pixels:

| Sensor | Phase correlation | SIFT + RANSAC |
|---|---|---|
| SPOT 6 | 0.06 (NIR) | 0.14 (NIR) |
| Pleiades Neo | 0.03 | 0.11 (blue) |
| Landsat 8 | 0.02 | 0.02 |
| Sentinel-2 | 0.07 (SWIR) | 0.08 (SWIR) |

All products are registered within their MS pixels to better than 0.15 pixels, below the 0.2 at
which S4 corrects. Landsat 8's NIR band gives no reliable estimate by either method, for the
spectral reason found in the feature study. Two lessons came out of this study:

* **Phase correlation is biased towards whole pixels** by the Hann window both images share (up
  to 0.15 pixels); iterating with Fourier shifts removes the bias.
* **SPOT 6's files misstate their own position.** Every band sat (-2.1, +2.2) m from where its
  georeferencing put it. The JP2 files store the first pixel's corner where the format means its
  centre; reading the world files instead fixed it (33 windows across the scene: (+0.01, +0.14)
  m afterwards).

**Every sensor against SPOT 6.** Windows of the other products inside the SPOT 6 footprint,
compared with the SPOT 6 PAN (1.5 m, orthorectified) carried onto their grids. Median
displacement on the ground:

| Sensor | East (m) | North (m) |
|---|---|---|
| Landsat 8 | -0.2 | +5.0 |
| Sentinel-2 | +1.3 | -6.0 |
| Pleiades Neo (across the viewing direction) | -3.8 | |

Landsat 8 sits within a third of its 15 m pixel of SPOT 6, Sentinel-2 within two thirds of its
10 m pixel: their georeferencing is good to a fraction of a pixel, which is what their own
specifications promise, not to the metre. Pleiades Neo is in sensor geometry: along its viewing direction the displacement is 0.78 m per
metre of terrain height error, which needs an elevation model to separate, so only the component
across it is a geolocation error.

## Fusion: which way of combining two images keeps the most?

```bash
python scripts/fusion_study.py
```

**Setup.** From every sensor's PAN, red, NIR and true colour, pairs of images are made, each sharp
where the other is blurred (three blur widths, two layouts, three noise levels; 1728 cases). Six
rules fuse each pair: the average, PCA weights, and the DWT and a trous wavelet transforms with
the larger coefficient or the larger local energy chosen. The *gain* is the PSNR above the
better of the two inputs.

**Results.** Median gain (dB):

| Method | No noise | 1% noise | 3% noise |
|---|---|---|---|
| average | 2.5 | 2.5 | 2.6 |
| PCA weights | 2.5 | 2.5 | 2.6 |
| DWT, largest | 12.3 | 10.4 | 5.7 |
| DWT, energy | 15.1 | 12.1 | 6.8 |
| a trous, largest | 16.0 | 12.6 | 6.2 |
| a trous, energy | **18.8** | **14.4** | **7.5** |

Gain against the number of levels (median over all cases):

| Levels | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| a trous | 7.2 | 13.5 | 16.6 | **17.8** | 17.7 | 17.7 |
| DWT | 3.9 | 7.5 | 12.3 | 12.9 | 13.1 | 13.0 |

**Findings.**

* **The a trous transform with an energy rule wins on every sensor and component**, 0.7 to 3.7 dB
  ahead of the DWT with the same rule (more without noise, less with it). Four levels are enough;
  more add nothing.
* **The DWT is not shift-invariant.** Moving both inputs by one pixel changes its result by 1.3
  to 2.0% of the scene's spread; the a trous transform, which does not decimate, changes by 0.
* **PCA weights equal the plain average** for two images of the same scene: their first principal
  component weighs both alike. On a real pair of different bands (red and near infrared), PCA
  follows the band with the larger variance, and its first component need not resemble either
  image's brightness. For SPOT 6 the first component of the four MS bands is 0.85 near infrared,
  which is why classic PCA pan-sharpening shifts colours (next study).

## Pan-sharpening: which method, on which sensor?

```bash
python scripts/pansharpening_study.py
```

**Setup.** Ten windows of 384 x 384 MS pixels at random positions in each product (seed 5). In
each, the blur between PAN and MS is measured and its median used for the sensor. Every method
is scored at reduced resolution (Wald's protocol: the degraded pair is sharpened and compared with
the delivered MS image) and at full resolution without a reference. Everything is in reflectance.

**Results.** ERGAS at reduced resolution (relative error of all bands, lower is better), median
of ten windows:

| Method | SPOT 6 | Pleiades Neo | Landsat 8 | Sentinel-2 |
|---|---|---|---|---|
| Interpolated MS | 5.39 | 5.12 | 5.03 | 4.55 |
| PCA | 6.39 | 3.09 | 5.34 | 6.99 |
| Gram-Schmidt, adaptive | 2.14 | 2.45 | 2.98 | 3.24 |
| PCA + a trous | 4.30 | 2.73 | 2.99 | 2.69 |
| A trous, additive | 3.00 | 2.51 | 3.02 | 2.73 |
| A trous, proportional | 2.97 | 2.49 | 3.73 | 2.85 |
| DWT, additive | 4.70 | 3.63 | 4.34 | 3.87 |
| MTF filter, additive | 2.79 | 2.48 | 2.90 | 2.69 |
| **MTF filter, regression** | **2.12** | **2.44** | **2.83** | **2.62** |
| MTF filter, proportional | 2.70 | 2.54 | 3.62 | 2.79 |

At full resolution, *detail* (correlation of the result's fine detail with the PAN's, higher is
better) and *consistency* (ERGAS of the degraded result against the delivered MS image, lower is
better):

| Method | Detail: SPOT 6 / Pleiades Neo / Landsat 8 / Sentinel-2 | Consistency: SPOT 6 / Pleiades Neo / Landsat 8 / Sentinel-2 |
|---|---|---|
| Interpolated MS | 0.10 / 0.14 / 0.27 / 0.35 | 1.80 / 1.44 / 2.06 / 1.75 |
| PCA | 0.73 / 1.00 / 0.99 / 0.97 | 6.03 / 2.42 / 4.93 / 6.29 |
| Gram-Schmidt, adaptive | 1.00 / 1.00 / 0.99 / 0.96 | 1.17 / 0.95 / 2.35 / 2.40 |
| DWT, additive | 0.79 / 0.90 / 0.85 / 0.78 | 1.72 / 1.28 / 2.03 / 1.62 |
| MTF filter, additive | 1.00 / 1.00 / 0.99 / 0.98 | 1.07 / 0.82 / 1.41 / 1.15 |
| **MTF filter, regression** | 1.00 / 1.00 / 0.99 / 0.96 | **0.99 / 0.82 / 1.38 / 1.11** |

The full table, with SAM, Q, sCC, PSNR, SSIM, NDVI error, QNR and its two parts for every
window, is `scores.csv`; `trade_off.png` plots error against detail.

**Findings.**

* **A filter matched to the measured blur, with regression gains, has the lowest error on all
  four sensors**, and the best consistency: degrading its result gives back the delivered MS
  image most closely. It is the pipeline's default.
* **Classic PCA is the worst method on three sensors**, worse than not sharpening at all. Its
  intensity is the first principal component, which follows the largest variance (near infrared
  on SPOT 6), not the PAN, so replacing it with the PAN shifts colours. Pleiades Neo is the
  exception, probably because its PAN reaches far into the near infrared (800 nm).
* Adaptive Gram-Schmidt is excellent where the PAN is a weighted sum of the MS bands (SPOT 6) and
  weaker where it is not (Sentinel-2's synthetic PAN, consistency 2.40).
* The decimated DWT's detail correlates only 0.78 to 0.90 with the PAN's, and it adds the most
  error of the detail methods: it is not shift-invariant, so its detail lands slightly
  differently at each position.
* QNR (in `scores.csv`) gives the interpolated MS image, which adds no detail at all, the best
  score on two sensors. It measures whether relations between images survived, not whether
  detail arrived, and is only read next to the detail score.

## The analysis-ready pipeline on all four sensors

```bash
python -m ipstudio.pipeline data/raw/<product> --window <row> <column> --damage-test
```

One region of 512 x 512 MS pixels per sensor, with the damage test (an 8% stripe pattern added to
the PAN and one band moved by (0.6, -0.4) MS pixels). The full reports, with every figure, are in
[docs/reports](reports/README.md).

| Region | ERGAS, interpolated | ERGAS, sharpened | Damaged, not corrected | Damaged, corrected |
|---|---|---|---|---|
| [SPOT 6](reports/spot6_7/report.md) | 6.94 | 2.25 | 2.29 | 0.21 |
| [Pleiades Neo](reports/pleiades_neo/report.md) | 5.48 | 2.20 | 1.92 | 0.20 |
| [Landsat 8](reports/landsat8_9_oli/report.md) | 5.91 | 2.99 | 1.05 | 0.13 |
| [Sentinel-2](reports/sentinel2_l1c/report.md) | 5.10 | 3.30 | 2.39 | 0.24 |

The first two columns are against the known answer of a degraded copy, the last two against the
undamaged result.

**Findings.**

* **On the delivered products no correction is needed.** No periodic pattern stands out, the
  largest band shift is 0.14 MS pixels (SPOT 6 NIR, below the 0.2 that matters), and deblurring
  raises the trial error (Landsat 8 +4.3%, Sentinel-2 +7.2%) or is not attempted because the
  provider already restored the PAN (SPOT 6, Pleiades Neo).
* **When there is damage, the same stages find and repair it.** In every run the stripes were
  found (amplitude 8.05 to 8.40% for the 8% added) and removed, the displaced band was the one
  moved back, and the error against the undamaged result fell by a factor of 8 to 11.
* **Sharpening always helps matching; for vegetation indices it depends on the sensor.** SIFT
  finds more of the right answer's keypoints after sharpening on every sensor (Pleiades Neo 79%
  against 10%, SPOT 6 48% against 2%). The NDVI error falls on SPOT 6 (0.037 against 0.050) and
  Landsat 8 (0.024 against 0.038) but rises on Pleiades Neo (0.058 against 0.043); the
  pan-sharpening study's ten windows per sensor agree. Proportional gains leave NDVI exactly as
  interpolated, since the factor they apply to every band cancels in the ratio.
