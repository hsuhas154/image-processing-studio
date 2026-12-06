"""Landing page: the problem the studio solves and how the stages fit together."""

from __future__ import annotations

import pandas as pd
import streamlit as st

STAGES = [
    (
        "S1",
        "Radiometric inspection",
        "Histograms, contrast stretch, gamma",
        "Is the dynamic range used? Any saturated or empty pixels?",
    ),
    (
        "S2",
        "Spectral diagnosis",
        "Fourier spectrum, band-stop and notch filters",
        "Is there periodic striping from the detector array?",
    ),
    (
        "S3",
        "Restoration",
        "Degradation model, inverse and Wiener filtering",
        "How much of the resolution lost to optics can be recovered?",
    ),
    (
        "S4",
        "Co-registration check",
        "SIFT, Harris, phase correlation",
        "Are PAN and MS aligned to sub-pixel accuracy?",
    ),
    (
        "S5",
        "Pan-sharpening",
        "PCA, a trous wavelet, Fourier high-pass injection",
        "How much detail can be injected without distorting the spectra?",
    ),
    (
        "S6",
        "Visual enhancement",
        "High-boost filtering, equalization",
        "What is the clearest product for a human interpreter?",
    ),
    (
        "S7",
        "Downstream value",
        "Edges, corners, HOG, SIFT, NDVI",
        "Does fusion make features more detectable, and does NDVI survive?",
    ),
    (
        "S8",
        "Evaluation",
        "PSNR, SSIM, ERGAS, SAM, Q, QNR, runtime",
        "Which method wins on which criterion, and at what cost?",
    ),
]


def render() -> None:
    """Draw the home page."""
    st.title("Image Processing Studio")
    st.markdown(
        "Earth-observation satellites deliver a **sharp single-band panchromatic (PAN)** image "
        "and a **coarser multispectral (MS)** image of the same scene. Neither is ideal for "
        "analysis on its own. This studio chains classical image-processing techniques to turn "
        "the raw pair into a **sharp, spectrally faithful, analysis-ready product**, and "
        "measures what every stage contributes."
    )
    st.subheader("The processing chain")
    table = pd.DataFrame(STAGES, columns=["Stage", "Step", "Techniques", "Question answered"])
    st.dataframe(table, hide_index=True, width="stretch")
    st.info(
        "Quantitative stages keep pixel values physically meaningful. Visual enhancement "
        "(stretching, high-boost, equalization) is applied only to display products and never "
        "feeds back into measurements such as NDVI or quality metrics."
    )
    st.caption("Every technique is also available on its own from the pages in the sidebar.")
