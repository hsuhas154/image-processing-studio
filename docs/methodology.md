# Methodology

How the studio turns a delivered satellite product into an analysis-ready one, why each step is
there, and how it decides whether to act. The mathematics behind each method is in
[algorithm_notes.md](algorithm_notes.md); the studies that chose between methods are in
[experiments.md](experiments.md).

## The problem

An Earth-observation satellite delivers two images of the same ground:

* a **panchromatic (PAN)** image: one broad band, fine pixels (0.3 m for Pleiades Neo, 1.5 m for
  SPOT 6, 15 m for Landsat 8);
* a **multispectral (MS)** image: several narrow bands (blue, green, red, near infrared and
  others), pixels 2 to 4 times coarser.

Neither is what an analyst wants. The PAN has the detail but no colour; the MS image has the
colours, which carry the physics (vegetation is dark in red and bright in near infrared), but not
the detail. The product to make is the MS image at the PAN's resolution, with its colours intact:
reflectances a vegetation index can be computed from, and a picture a person can read.

The difficulty is that "sharper" is easy and "right" is hard. Any edge filter makes an image look
sharper; adding the PAN's detail to the colours shifts them wherever the PAN and a band see
different wavelengths. So every step is measured, and the measurements decide.

## Sensors and data

Four products of the same area (La Crau, southern France, 2024) are used throughout:

| Sensor | PAN | MS bands | Ratio | Format |
|---|---|---|---|---|
| SPOT 6 | 1.5 m | 4 (blue, green, red, NIR) at 6 m | 4 | orthorectified JP2 |
| Pleiades Neo | 0.3 m | 6 (deep blue to NIR, red edge) at 1.2 m | 4 | sensor geometry JP2 with RPCs |
| Landsat 8 | 15 m | 7 (coastal to SWIR) at 30 m | 2 | Collection 2 Level-1 GeoTIFF |
| Sentinel-2 | none (synthetic: mean of the 10 m bands) | 6 at 20 m | 2 | L1C JP2 |

Every sensor is described in [configs/sensors.yaml](../configs/sensors.yaml): file patterns,
band names, resolution ratio, how digital numbers become reflectance, the value marking missing
data, and the published modulation transfer function (MTF) where known. A new sensor is a new
entry, not new code. Everything downstream works in **reflectance**: digital numbers carry
offsets (about 5000 in Landsat) that hide errors and break proportional methods.

Two georeferencing details turned out to matter and are handled on reading:

* **Grid offset.** The centre of an MS pixel is not always the centre of its block of PAN pixels.
  For Landsat and Pleiades Neo it is half a PAN pixel off. Ignoring it shifts every colour
  against its detail, so the offset is computed from the two georeferencings and honoured by
  every resampling.
* **SPOT 6 corner convention.** The JP2 files store the first pixel's corner where the format
  expects its centre, which moved the MS image 2.25 m against the PAN. The world files (.J2W)
  agree with the product's metadata and are read instead; afterwards 33 windows across the scene
  measured (+0.01, +0.14) m instead of (-2.25, +2.39) m.

## The chain

Eight stages, in this order. Stages 2 to 4 are corrections, and each one measures its defect
before it acts.

| Stage | Question | Measures | Acts when |
|---|---|---|---|
| S1 Inspect | Is the data's range used, and is any of it saturated or missing? | levels used, saturated and empty pixels, per band | always (converts to reflectance) |
| S2 Stripes | Does the PAN carry a periodic pattern from the instrument? | spikes in the PAN's spectrum, then the fitted pattern's amplitude | amplitude above 1% of the PAN's spread |
| S3 Blur | How blurred are the images, and does deblurring the PAN help? | the blur between PAN and MS; a trial sharpening with and without deblurring | the trial's error falls by at least 1% and consistency does not worsen |
| S4 Align | Do all bands and the PAN show the same ground in the same pixel? | each band's sub-pixel shift and its uncertainty | a shift above 0.2 MS pixels, certainly there |
| S5 Sharpen | What do the bands look like at the PAN's resolution? | | always |
| S6 Present | What is the best image for a person to look at? | | always (visual branch) |
| S7 Use | Does sharpening help what comes after? | keypoints recovered and NDVI error on a degraded copy whose answer is known | always |
| S8 Score | How good is the product, in numbers? | Wald's protocol and full-resolution checks | always |

The thresholds are settings ([configs/pipeline.yaml](../configs/pipeline.yaml)). Each correction
also has a policy: `auto` acts when the measurement says so, `always` acts regardless, `never`
only reports. The report states what each stage found either way.

### Three rules

**Measure first, then correct.** Every operation costs something: a filter removes some of the
scene with the defect, resampling softens, deblurring amplifies noise. For good data the right
answer is to change nothing, and on all four products the measurements say so: no periodic
pattern, no band shifted by more than 0.14 MS pixels (the limit is 0.2), and no deblurring that
improves the result.
That is a finding, not a failure; the damage test below shows the same stages act when there is
something to correct.

**Pictures are never measured.** Two branches run through the chain. The *quantitative* branch
holds reflectances and everything computed from them. The *visual* branch holds images made for
people: stretched, boosted, clipped. A stage declares which results it needs and which it gives,
and the chain refuses to run if a quantitative stage would read a visual result. Only S6 is
visual, and nothing reads its picture.

**Damage on purpose.** On real products the corrections rarely act, so a test is needed that
they work when they should. With `--damage-test` the region is damaged in known ways: a periodic
pattern (8% of the PAN's spread at a chosen frequency) is added to the PAN and one band is moved
by a known sub-pixel amount. The chain runs on the damaged copy, and its result is compared with
that of the undamaged region: on SPOT 6 the error falls from ERGAS 2.29 uncorrected to 0.21
corrected, and the band that was moved is the one moved back.

### S1 Inspect

Digital numbers are read with their radiometric gain and offset (from the product's metadata or
the sensor's entry) and converted to reflectance. The stage reports how many distinct levels each
band uses (a band using few levels was quantised coarsely), what share sits at the highest
value (saturation, which no later stage can undo) and what share is missing. Missing pixels
(outside the imaged strip, for example) stay marked and are never treated as dark ground.

### S2 Stripes

Push-broom sensors can leave a periodic pattern: detectors with slightly different responses, or
electronic interference. In the spectrum a sinusoid is a pair of isolated spikes, far above the
smooth decay of natural scenes. The spikes are found against their *local* background, like a
constant-false-alarm-rate radar detector, because near the centre of the spectrum a ring-wide
background mixes the scene's bright edge ridges with dark areas and hides real spikes.

Removal does not use a notch filter, which removes the scene's own content at those frequencies
too and rings at the borders. Instead the pattern is *fitted*: sinusoids at the detected
frequencies, amplitude and phase by least squares, subtracted. Where the image is clipped the
pattern is partly cut off, so the subtraction is weighted locally (optimum notch filtering) and
clipped pixels are restored from their neighbours within the bound the clipping implies.

The pattern's amplitude decides: below 1% of the PAN's spread it is reported and left alone.

### S3 Blur

Two blurs matter. The first is between the PAN and the MS image: an MS pixel is not only bigger,
its optics and detectors blur more. It is measured from the pair itself, as the Gaussian width
for which the blurred and sampled PAN is best explained by a weighted sum of the MS bands. This
is the blur between the images *as delivered*, after any restoration on the ground, which
published MTFs do not describe. Sharpening needs it: the detail to add is exactly what the MS
image lacks.

The second is the PAN's own blur. A PAN that the provider has not restored can be deblurred with
a Wiener filter built from the sensor's MTF; its noise level and the scene's spectrum are read
from the image itself, so nothing is tuned. Whether that helps is not assumed. A trial sharpening
on a degraded copy is scored with and without deblurring, and the PAN is deblurred only if the
error falls by at least 1% and consistency does not get worse. Deblurring raises the trial error
by 4.3% on Landsat 8 and by 7.2% on Sentinel-2, so it is left out; products whose PAN the
provider has already restored (SPOT 6, Pleiades Neo) are not deblurred twice.

### S4 Align

A band a fraction of a pixel off gets the PAN's detail in the wrong place, which shows as
coloured fringes along edges. Measuring the shift is harder than it sounds, because bands look
different: comparing near infrared with the PAN directly mistakes vegetation contrast for shifts
of up to 0.3 pixels. Each band is therefore compared with a *prediction of itself* from the PAN
and the other bands, which has the band's appearance at the other images' position. The shift is
measured per tile by a linearised regression, the median taken, and the tiles' scatter gives its
uncertainty.

Only the worst band is corrected at a time, because a displaced band spoils the predictions of
the others; then everything is measured again. The correction is a windowed-sinc resampling,
which keeps detail up to nearly the finest period.

### S5 Sharpen

Every method in the studio adds the PAN's detail to the interpolated MS bands,
$\widehat{M}_k = \widetilde{M}_k + g_k (P - P_L)$, and differs only in two choices: the smooth PAN
$P_L$ (what the MS image already shows) and the gain $g_k$ (how much detail each band gets). The
default is a Gaussian filter of the measured blur for $P_L$, applied through the same sampling
and interpolation as the MS bands, with regression gains, $g_k = \mathrm{cov}(M_k, P_L) /
\mathrm{var}(P_L)$, so a band that does not follow the PAN receives little of its detail. It
had the lowest error on all four sensors in the pan-sharpening study. Eight other methods and
plain interpolation are available for comparison.

Reflectance cannot be negative. Next to bright edges the added detail can overshoot below zero;
those values (a few thousandths of a percent) are set to 0, and the report says how many.

### S6 Present

The picture for people: red, green and blue stretched to their middle 98% and sharpened with a
high-boost filter, $H = 1 + (A - 1) H_{hp}$, which adds the image's fine detail back on top of
it. It is for display only, written as a PNG, and lives in the visual branch.

### S7 Use

Sharpening is for something. On a degraded copy whose right answer is the delivered MS image,
two downstream uses are scored with and without sharpening:

* **matching**: the share of SIFT keypoints of the right answer found again. Sharpening helps on
  every sensor (Pleiades Neo: 79% sharpened, 10% interpolated);
* **vegetation**: the mean error of NDVI, $(\mathrm{NIR} - \mathrm{red}) / (\mathrm{NIR} +
  \mathrm{red})$. Here the answer depends on the sensor, which is why it is measured. Sharpening
  lowers the error on SPOT 6 (0.037 against 0.050 interpolated) and Landsat 8 (0.024 against
  0.038) but raises it on Pleiades Neo (0.058 against 0.043), where the detail the PAN gives red
  and near infrared differs from the detail those bands really have, and a ratio of two bands
  amplifies such differences. Sentinel-2's NDVI comes from bands delivered at full resolution.
  Proportional gains leave NDVI exactly as interpolated: they multiply every band of a pixel by
  the same factor, which cancels in the ratio.

### S8 Score

The sharp multispectral image that sharpening aims at does not exist, so two kinds of score are
used together (formulas in [algorithm_notes.md](algorithm_notes.md#scoring-pan-sharpening)).

* **Reduced resolution** (Wald's protocol). Both images are degraded by the resolution ratio,
  with the pair's own measured blur, and the degraded pair is sharpened. The result has the
  original MS image's resolution, which is then the reference: ERGAS (relative error of all
  bands), SAM (spectral angle), Q (local agreement), sCC (agreement of fine detail) and the
  NDVI error. The assumption is that a method ranks the same at both scales.
* **Full resolution**, without a reference: QNR (whether the relations between bands and with
  the PAN survived), *detail* (correlation of the result's fine detail with the PAN's) and
  *consistency* (degrading the result must give back the MS image it came from).

QNR is never read alone: the interpolated MS image changes nothing and so keeps every relation,
scoring well with no new detail at all. Next to the detail score it means something.

## Regions and whole scenes

A whole Pleiades Neo PAN band has 1.44 billion pixels; six MS bands at that resolution hold 70 GB
as double-precision floats. The studio never needs them in memory at once.

**One memory policy.** [configs/processing.yaml](../configs/processing.yaml) sets a budget (10 GB,
never more than 70% of the machine's RAM) for every run, from the app or the command line. Each
operation declares how much memory it needs per pixel and how far its result depends on its
neighbours (its *reach*). A planner decides: the whole image at once if it fits, otherwise blocks
read with a halo equal to the reach, processed in parallel and written in place. For a local
operation both give the same result to rounding, which the tests check for every filter and
every sharpening method.

**Global quantities are fixed first.** Some steps depend on the whole scene: band statistics for
the gains, the blur between PAN and MS, a stripe pattern. These are measured once (on a sample
of blocks, or in a streaming pass), then held fixed, so no seams appear between blocks.

**The pipeline works on a region** (512 x 512 MS pixels by default), where every stage, figure
and score fits in memory. With `--full-scene` the whole product is then sharpened with what the
region decided: the method, the measured blur, the band shifts, and the stripe removal and
deblurring if the region needed them. Stripes are refitted to the whole PAN (their frequencies
refined first, since an error far below the region's resolution drifts by whole periods across
the scene); deblurring uses the noise level and spectrum measured on the region, so every block
gets the same filter. The whole Landsat 8 scene (15 580 x 15 360 PAN pixels, seven bands) takes
80 s and 3.5 GB with deblurring; the whole Pleiades Neo scene about 7.5 minutes and 6 GB.

## What a run writes

Each run gets a folder `experiments/results/<date>_<time>_pipeline_<sensor>/`:

* `products/`: the sharpened bands and the NDVI map as GeoTIFFs (reflectance, with the
  product's georeferencing), the picture as PNG, and with `--full-scene` the whole scene;
* `report.md` with its `figures/`: what every stage found, the products, the checks, the scores
  and the damage test;
* `scores.csv`, `run.json` (everything the stages measured) and `config.yaml`, the settings that
  repeat the run exactly.

The app's Pipeline page writes the same folder, and its Experiments page shows saved runs side by
side. Published runs for the four sensors are in [docs/reports](reports/README.md).

## Limits

* **Sharpening adds detail, not spectral information.** Whether a band ratio such as NDVI gets
  better or worse depends on how well the PAN's detail matches each band's; S7 measures it for
  every run rather than assuming either.
* **Reduced-resolution scores assume scale invariance.** A method's rank at the lower scale is
  taken to hold at the full one; the full-resolution checks are there because it may not.
* **Pleiades Neo is in sensor geometry.** Its PAN and MS images are registered to each other,
  which is all sharpening needs, but its position on the ground depends on the terrain height
  (0.78 m of displacement per metre of height error at its 37 degree incidence), which needs an
  elevation model this project does not use.
* **Sentinel-2 has no PAN.** The mean of its four 10 m bands stands in for one, so its 20 m bands
  are sharpened by a factor of 2 with a "PAN" that contains near infrared.
* **The blur is one number per scene.** A whole scene is sharpened with the blur measured on a
  region, or on a sample of the scene; across a very large scene the optics may vary.
