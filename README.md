# Image Processing Studio

A classical digital image-processing toolkit that turns raw satellite imagery into a sharp,
spectrally faithful, analysis-ready product, and measures what every stage contributes.

Earth-observation satellites deliver a sharp single-band panchromatic (PAN) image and a coarser
multispectral (MS) image of the same scene. The studio chains classical techniques (histogram
analysis, Fourier-domain filtering, restoration, feature-based co-registration, PCA and wavelet
fusion, high-boost enhancement) into a pipeline that fuses the two, and evaluates the result
with reference and no-reference quality metrics. Every algorithm is also usable on its own,
through a Streamlit interface or as a plain Python function.

The emphasis is on implementing the mathematics directly rather than treating library calls as
black boxes. It works with SPOT 6/7, Pleiades Neo, Landsat 7/8/9 and Sentinel-2 products, and on
whole scenes of any size in bounded memory.

**Documentation:** [methodology](docs/methodology.md) (what each stage does and why),
[experiments](docs/experiments.md) (the studies behind every choice, with their numbers),
[algorithm notes](docs/algorithm_notes.md) (the mathematics), and the
[pipeline reports](docs/reports/README.md) of the four sensors.

## The analysis-ready pipeline

```bash
python -m ipstudio.pipeline data/raw/<product> --window <row> <column> --damage-test
```

`<product>` is the folder of any supported scene; its sensor is recognised from the files. `--window` is
the top-left corner of the region in MS pixels; without it, the middle of the scene is used. For example,
one command for each sensor:

```bash
python -m ipstudio.pipeline data/raw/spot6_la_crau_2024 --window 1308 1387 --damage-test
python -m ipstudio.pipeline data/raw/pleiades_neo4_2024 --window 3584 5608 --damage-test
python -m ipstudio.pipeline data/raw/landsat8_la_crau_2024 --window 1993 4326 --damage-test
python -m ipstudio.pipeline data/raw/sentinel2_l1c_la_crau_2024 --window 3153 3256 --damage-test
```

Eight stages turn a delivered product into sharp, measured reflectances:

```mermaid
flowchart LR
    P[PAN + MS product] --> S1[S1 Inspect]
    S1 --> S2[S2 Stripes]
    S2 --> S3[S3 Blur]
    S3 --> S4[S4 Align]
    S4 --> S5[S5 Sharpen]
    S5 --> S7[S7 Use]
    S5 --> S8[S8 Score]
    S5 -.-> S6[S6 Present]
    S6 -.-> PIC[Picture, for people only]
    S8 --> OUT[Sharpened bands, NDVI, report]
```

Three ideas hold it together:

* **Measure first, then correct.** Each correction acts only when its own measurement asks for it, and
  the report says what was found either way. For good data the right answer is to change nothing.
* **Pictures are never measured.** Stretched and boosted images are for people. A stage that measures
  cannot read them; the code refuses it.
* **Damage on purpose.** With `--damage-test` a known pattern and a known band shift are added, found
  and undone, and the result is compared with that of the undamaged region.

| Region of 512 x 512 MS pixels | ERGAS, interpolated | ERGAS, sharpened | Damaged, not corrected | Damaged, corrected |
|---|---|---|---|---|
| [SPOT 6](docs/reports/spot6_7/report.md) | 6.94 | 2.25 | 2.29 | 0.21 |
| [Pleiades Neo](docs/reports/pleiades_neo/report.md) | 5.48 | 2.20 | 1.92 | 0.20 |
| [Landsat 8](docs/reports/landsat8_9_oli/report.md) | 5.91 | 2.99 | 1.05 | 0.13 |
| [Sentinel-2](docs/reports/sentinel2_l1c/report.md) | 5.10 | 3.30 | 2.39 | 0.24 |

ERGAS is the relative error over all bands (0 is best): the first two columns against the known answer
of a degraded copy, the last two against the undamaged result. Every run writes the sharpened bands,
an NDVI map, a picture, all scores, its settings and a report with figures. `--full-scene` adds the
whole scene, with the stripe removal and deblurring the region needed. The sensor names above open
the [reports](docs/reports/README.md) of these runs; [methodology.md](docs/methodology.md) explains
each stage. The app's Pipeline page runs the same chain on a region you choose.

## Techniques

**Fourier-domain processing** (`ipstudio.frequency`)

* 2-D DFT from its definition, a radix-2 Cooley-Tukey FFT, and the production FFT path.
* Ideal, Gaussian and Butterworth low-pass, high-pass, band-pass and band-reject filters.
  Cutoffs are in cycles per pixel, so a filter means the same on a tile and on a full scene.
* High-boost `H = 1 + (A - 1) H_hp` (brightness preserved), high-frequency emphasis
  `k1 + k2 H_hp`, and Laplacian sharpening; colour images are sharpened on luminance.
* Periodic-noise removal: automatic detection of spectral spikes against their local
  background (including harmonics and mixing products of clipped noise), then either notch
  filtering or optimum notch filtering with fitted sinusoids, which stays clean up to the
  borders; pixels clipped in the noisy image are restored from their neighbours. Phase
  correlation for sub-pixel translation between images.

**Spatial domain** (`ipstudio.spatial`)

* Histogram equalization, CLAHE and histogram matching; contrast stretch, gamma, logarithm.
* Correlation and convolution from their definitions (direct, separable, FFT); box, Gaussian,
  median and bilateral filters, Laplacian and unsharp sharpening.

**Restoration** (`ipstudio.restoration`, `ipstudio.evaluation`)

* Degradation model with sensor MTFs; inverse, Wiener and constrained least-squares filters that
  estimate the noise themselves; PSNR, SSIM and edge preservation.
* MTF measurement from slanted edges or against a sharper reference image.

**Features and co-registration** (`ipstudio.features`)

* Canny, Harris, Shi-Tomasi and HOG from their definitions, with multi-band gradients; SIFT
  (OpenCV) with its stages shown; matching and RANSAC.
* Sub-pixel registration by phase correlation and by SIFT, within and between sensors.
* Alignment of single bands against a prediction from all others, which tells a shift from a
  difference in content.

**Image fusion** (`ipstudio.fusion`)

* PCA with an own Jacobi eigen-solver; the a trous wavelet transform.
* Fusion by averages, PCA weights and wavelet rules, scored with and without a reference.

**Pan-sharpening** (`ipstudio.fusion.pansharpening`, `ipstudio.evaluation.wald`)

* Nine methods in one formula, compared with plain interpolation: PCA, adaptive Gram-Schmidt,
  a trous, DWT and filters matched to the sensor, with additive, regression or proportional gains.
* The blur between the delivered PAN and MS images is measured from the images themselves, and the
  offset between their grids is honoured.
* Scored by Wald's protocol (ERGAS, SAM, Q, detail, NDVI error) and at full resolution (QNR,
  detail, consistency). On ten windows per product, the matched filter with regression gains has
  the lowest ERGAS on all four sensors ([experiments.md](docs/experiments.md#pan-sharpening-which-method-on-which-sensor)).

**Full scenes** (`ipstudio.core.blocks`, `ipstudio.io.block_io`)

One memory policy ([configs/processing.yaml](configs/processing.yaml): 10 GB, never more than
70% of the machine's RAM) governs every run, from the app or the command line. A planner
estimates each operation's peak memory and processes the image whole when it fits, otherwise
block by block with a halo equal to the kernel reach; for local operations both give the same
result. The full 1.44-gigapixel Pleiades Neo PAN band is filtered in about 72 seconds using
about 2 GB of memory. Any product, with any preset from [configs/filters.yaml](configs/filters.yaml):

```bash
python scripts/filter_scene.py --product-dir data/raw/<product> --preset <preset>
python scripts/filter_scene.py --product-dir data/raw/pleiades_neo4_2024 --preset highboost_gaussian
```

Whole scenes are pan-sharpened the same way; the full Pleiades Neo scene (1.44 gigapixels, six
bands) takes about 7.5 minutes and 6 GB:

```bash
python scripts/pansharpen_scene.py --product-dir data/raw/<product>
python scripts/pansharpen_scene.py --product-dir data/raw/pleiades_neo4_2024
```

Both scripts recognise the sensor from the product's files; `--help` lists their options.
`filter_scene.py` filters the PAN band; Sentinel-2 has none, so give it `--component hr` (its four
10 m bands) or `--component ms`.

**Interactive app**: Home; Pipeline (the whole chain on a region chosen on the scene's preview,
with the damage test, downloads and a saved run like the command line's) and Experiments (saved
pipeline runs, two side by side, and every study's tables and figures); Scene Browser and Data
Explorer; Spatial Domain, Frequency Domain, Restoration, Image Fusion, Pan-Sharpening and Features.
Every page can save its settings as YAML, and the Pipeline page reads them back.

**Notebooks**: [01 Image exploration](notebooks/01_image_exploration.ipynb),
[02 Fourier transform](notebooks/02_fourier_transform.ipynb),
[03 Frequency filters](notebooks/03_frequency_filters.ipynb),
[04 Restoration](notebooks/04_restoration.ipynb),
[05 Feature extraction](notebooks/05_feature_extraction.ipynb),
[06 Image fusion](notebooks/06_image_fusion.ipynb),
[07 Pan-sharpening](notebooks/07_pan_sharpening.ipynb) and
[08 Analysis-ready pipeline](notebooks/08_analysis_ready_pipeline.ipynb). They run on the tiles
in `data/processed`; `python scripts/run_notebooks.py` reruns them all from a clean kernel.

**Studies**: `scripts/*_study.py` compare the methods of each part on all four sensors; their
questions, results and conclusions are in [docs/experiments.md](docs/experiments.md).

## Installation

```bash
conda env create -f environment.yml
conda activate image-processing-studio
```

Or with Docker, which needs no Python setup. The image holds the code only; the data folder is
mounted when the container starts:

```bash
docker build -t image-processing-studio .
docker run --rm -p 8501:8501 -v "$PWD/data:/data" image-processing-studio
```

The app is then at http://localhost:8501. Any command runs in the container the same way, for
example the pipeline:

```bash
docker run --rm -v "$PWD/data:/data" -v "$PWD/experiments/results:/app/experiments/results" \
    image-processing-studio python -m ipstudio.pipeline /data/raw/<product> --damage-test
```

## Preparing data

Satellite products are not part of the repository: [data/README.md](data/README.md) lists the
supported sensors and where to get their products. Place each product, unzipped, in its own folder
under `data/raw/`. The pipeline and the whole-scene scripts read products directly; the app pages
and the notebooks work on co-located PAN/MS tiles cut from them:

```bash
python scripts/make_tiles.py --product-dir data/raw/<product>
```

## Running the app

```bash
streamlit run src/ipstudio/app/main.py
```

## Running the tests

```bash
python -m pytest
```

## Author

Suhas H

This project grew out of a course project for GNR607 (Satellite Image Processing) at
IIT Bombay.

## License

MIT. See [LICENSE](LICENSE).
