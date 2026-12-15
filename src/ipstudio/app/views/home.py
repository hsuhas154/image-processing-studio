"""Landing page: the problem the studio solves and how the stages fit together."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ipstudio.pipeline.stages import STAGES

#: How each stage of the pipeline (``ipstudio.pipeline.stages``) answers its question.
TECHNIQUES = {
    "S1": "Value statistics of every band: levels used, saturated and empty pixels",
    "S2": "Fourier spectrum, peaks against their local background, fitted sinusoids subtracted",
    "S3": "Blur measured from the PAN and MS images; Wiener deblurring tried where the answer "
    "is known",
    "S4": "Each band against a prediction from the PAN and the other bands; sub-pixel shifts",
    "S5": "PAN detail injected through a filter matched to the measured blur, regression gains",
    "S6": "Percentile stretch and high-boost filter, for display only",
    "S7": "NDVI and SIFT keypoints, on a degraded copy whose right answer is known",
    "S8": "Wald's protocol (ERGAS, SAM, Q, detail) and full-resolution QNR and consistency",
}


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
    table = pd.DataFrame(
        [(s.key, s.title, s.question, TECHNIQUES[s.key]) for s in STAGES],
        columns=["Stage", "Step", "Question", "How"],
    )
    st.table(table, hide_index=True)  # static, so the longer sentences wrap
    st.info(
        "Quantitative stages keep pixel values physically meaningful. Visual enhancement "
        "(stretching, high-boost) is applied only to display products and never feeds back into "
        "measurements such as NDVI or quality metrics. Stripes, blur and alignment are corrected "
        "only when their measurement shows a need."
    )
    st.markdown(
        "The **Pipeline** page runs the whole chain on a region of any delivered product, and "
        "**Experiments** shows saved runs and studies. From the command line, the same chain "
        "writes a report with figures and scores:"
    )
    st.code(
        "python -m ipstudio.pipeline data/raw/<product> --window <row> <column> --damage-test",
        language="bash",
    )
    st.caption("Every technique is also available on its own from the pages in the sidebar.")
