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

> **Status:** under active development. The package layout and foundations are being built;
> algorithm modules, the interactive app and documented results will follow.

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
