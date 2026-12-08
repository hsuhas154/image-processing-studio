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
black boxes.

> **Status:** under active development. Available now: multi-sensor input (SPOT 6/7, Pleiades
> Neo, Landsat 7/8/9, Sentinel-2), full-scene block processing in bounded memory, and the
> Fourier-domain module. Spatial processing, restoration, feature extraction, fusion and
> pan-sharpening follow.

## What works so far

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

**Full scenes** (`ipstudio.core.blocks`, `ipstudio.io.block_io`)

One memory policy ([configs/processing.yaml](configs/processing.yaml): 10 GB, never more than
70% of the machine's RAM) governs every run, from the app or the command line. A planner
estimates each operation's peak memory and processes the image whole when it fits, otherwise
block by block with a halo equal to the kernel reach; for local operations both give the same
result. The full 1.44-gigapixel Pleiades Neo PAN band is filtered in about 72 seconds using
about 2 GB of memory. For example:

```bash
python scripts/filter_scene.py --product-dir data/raw/spot6_la_crau_2024 --component pan --preset highboost_gaussian
```

Filter presets are in [configs/filters.yaml](configs/filters.yaml).

**Interactive app**: Scene Browser (whole-scene previews, region selection), Data Explorer and
Frequency Domain pages.

**Notebooks**: [02 Fourier transform](notebooks/02_fourier_transform.ipynb) and
[03 Frequency filters](notebooks/03_frequency_filters.ipynb).

## Installation

```bash
conda env create -f environment.yml
conda activate image-processing-studio
```

## Preparing data

Satellite products are not part of the repository. Place them under `data/raw/` and cut
co-located PAN/MS tiles as described in [data/README.md](data/README.md).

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
