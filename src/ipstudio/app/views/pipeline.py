"""Pipeline page: run the analysis-ready chain on a region of a delivered product.

The page is the command line's ``python -m ipstudio.pipeline`` with its settings as controls:
choose a product and a region on its preview, set the corrections, the sharpening and the
picture, optionally add the damage test, and run. Every stage reports what it measured and
whether it acted; the products, checks and scores follow. Nothing is written to disk until
"Save run" is pressed, which writes the same folder as the command line.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from ipstudio.app.components import (
    image_grid,
    outline_window,
    pixel_exact_row,
    raw_products,
    scene_preview,
    sensors,
)
from ipstudio.core.config import ConfigError, from_dict, to_dict
from ipstudio.core.paths import EXPERIMENTS_DIR, RAW_DIR
from ipstudio.core.types import Raster
from ipstudio.fusion.pansharpening import METHODS
from ipstudio.io.image_io import encode_image
from ipstudio.io.raster_io import describe_raster, geotiff_bytes
from ipstudio.io.sensors import SensorSpec, find_band_file
from ipstudio.pipeline.config import (
    CorrectionSettings,
    DamageSettings,
    PipelineConfig,
    RegionSettings,
    SharpeningSettings,
    VisualSettings,
    command_line,
    load_pipeline_config,
)
from ipstudio.pipeline.damage import DamageTest, run_damage_test
from ipstudio.pipeline.figures import checks_figure, damage_panels, overview_panels, zoom_panels
from ipstudio.pipeline.report import save_run, score_rows
from ipstudio.pipeline.runner import PipelineRun, StageRecord, open_region, run_pipeline
from ipstudio.pipeline.stages import all_bands
from ipstudio.visualization.display import percentile_stretch, to_uint8

REGION_SIZES = (256, 384, 512, 768, 1024)
POLICIES = ("auto", "always", "never")
POLICY_HELP = (
    "auto: correct only when the measurement shows a need; always: correct whatever it shows; "
    "never: measure and report only."
)
SETTINGS_FILE = "pipeline_settings.yaml"


@dataclass(frozen=True)
class Result:
    """A finished run on the page, with what it was made from."""

    product: str
    config: PipelineConfig
    damage_test: bool
    run: PipelineRun
    test: DamageTest | None
    seconds: float

    def made_from(self, product: str, config: PipelineConfig, damage_test: bool) -> bool:
        """Whether the run belongs to these settings."""
        return (self.product, self.config, self.damage_test) == (product, config, damage_test)


def render() -> None:
    """Draw the Pipeline page."""
    st.title("Pipeline")
    st.markdown(
        "The whole chain on one region of a delivered product: inspect, remove stripes, deblur, "
        "align, sharpen, present, use, score. Each correction measures its defect first and acts "
        "only when it matters; the picture for people is made last and never measured."
    )
    products = raw_products()
    if not products:
        st.info("No products found under data/raw. See data/README.md for supported sensors.")
        return

    sb = st.sidebar
    sb.subheader("Product")
    product = sb.selectbox("Product", list(products))
    sensor = sensors()[products[product]]
    base, version = _base_settings()
    config, damage_test = _settings(product, products[product], base, version)

    sb.divider()
    sb.download_button(
        "Settings (YAML)",
        yaml.safe_dump(to_dict(config), sort_keys=False),
        file_name=SETTINGS_FILE,
        mime="application/x-yaml",
        help="Load it here again, or give it to the command line with --config.",
    )

    st.caption("Command line for the same run:")
    st.code(command_line(product, config, damage_test=damage_test, settings_file=SETTINGS_FILE))
    if "--config" in command_line(product, config, settings_file=SETTINGS_FILE):
        st.caption(f"Save the settings from the sidebar as `{SETTINGS_FILE}` first.")

    if st.button("Run the pipeline", type="primary"):
        st.session_state["pipeline_result"] = _run(product, sensor, config, damage_test)
    result: Result | None = st.session_state.get("pipeline_result")
    if result is None:
        st.info(
            "Choose the region and the settings, then run. A region of 512 x 512 MS pixels "
            "takes 10 to 20 s, and about a minute with the damage test."
        )
        return
    if not result.made_from(product, config, damage_test):
        st.warning("The settings have changed since this run. Run the pipeline again to update it.")
    _show(result)


def _base_settings() -> tuple[PipelineConfig, str]:
    """Return the settings the controls start from: an uploaded file, or the default file."""
    upload = st.sidebar.file_uploader(
        "Load settings (YAML)",
        type=["yaml", "yml"],
        help="A file saved from this page or written for the command line.",
    )
    if upload is None:
        return load_pipeline_config(), "default"
    try:
        config = from_dict(PipelineConfig, yaml.safe_load(upload.getvalue()) or {})
    except (ConfigError, ValueError, yaml.YAMLError) as error:
        st.sidebar.error(f"{upload.name} was not used: {error}")
        return load_pipeline_config(), "default"
    return config, f"{upload.name}_{upload.size}"


def _settings(
    product: str, sensor_name: str, base: PipelineConfig, version: str
) -> tuple[PipelineConfig, bool]:
    """Every setting as a control; widget keys follow the loaded file, so loading resets them."""
    sb = st.sidebar
    sensor = sensors()[sensor_name]

    def key(name: str) -> str:
        return f"pipeline_{version}_{name}"

    sb.subheader("Region")
    sizes = sorted({*REGION_SIZES, base.region.size})
    size = sb.selectbox(
        "Side (MS pixels)", sizes, index=sizes.index(base.region.size), key=key("size")
    )
    region = _region(product, sensor_name, size, base.region, key)

    sb.subheader("Corrections")
    c = base.corrections
    stripes = sb.selectbox(
        "Stripes", POLICIES, POLICIES.index(c.stripes), help=POLICY_HELP, key=key("stripes")
    )
    deblur = sb.selectbox(
        "Deblurring", POLICIES, POLICIES.index(c.deblur), help=POLICY_HELP, key=key("deblur")
    )
    alignment = sb.selectbox(
        "Alignment", POLICIES, POLICIES.index(c.alignment), help=POLICY_HELP, key=key("align")
    )
    with sb.expander("When a defect matters"):
        stripe_percent = st.number_input(
            "Stripes from (% of the PAN's spread)",
            0.0,
            50.0,
            float(c.stripe_percent),
            0.1,
            key=key("stripe_percent"),
        )
        shift_px = st.number_input(
            "Shift from (MS pixels)", 0.0, 5.0, float(c.shift_px), 0.05, key=key("shift_px")
        )
        gain = st.number_input(
            "Deblurring must lower the error by (%)",
            0.0,
            50.0,
            float(c.deblur_gain_percent),
            0.5,
            key=key("deblur_gain"),
        )

    sb.subheader("Sharpening")
    methods = list(METHODS)
    method = sb.selectbox(
        "Method", methods, methods.index(base.sharpening.method), key=key("method")
    )
    strength = sb.slider(
        "Strength",
        0.0,
        1.5,
        float(base.sharpening.strength),
        0.05,
        key=key("strength"),
        help="1 is the method as published; 0 adds no PAN detail.",
    )

    sb.subheader("Picture (display only)")
    v = base.visual
    clip = sb.slider(
        "Cut off at either end (%)", 0.0, 10.0, float(v.clip_percent), 0.5, key=key("clip")
    )
    boost = sb.slider("High-boost factor A", 1.0, 3.0, float(v.boost), 0.1, key=key("boost"))
    cutoff = sb.slider(
        "Boost beyond (cycles per pixel)", 0.02, 0.45, float(v.cutoff), 0.01, key=key("cutoff")
    )

    sb.subheader("Damage test")
    damage_test = sb.checkbox(
        "Damage the region on purpose, then repair it",
        key=key("damage"),
        help="A known periodic pattern on the PAN and one MS band moved: the pipeline must find "
        "and undo both. Takes about three times as long.",
    )
    damage = base.damage
    if damage_test:
        damage = _damage(sensor, base.damage, key)

    config = PipelineConfig(
        region=region,
        corrections=CorrectionSettings(stripes, deblur, alignment, stripe_percent, shift_px, gain),
        sharpening=SharpeningSettings(method, strength),
        visual=VisualSettings(clip, boost, cutoff),
        damage=damage,
    )
    return config, damage_test


def _region(
    product: str, sensor_name: str, size: int, start: RegionSettings, key
) -> RegionSettings:
    """Choose the region's place on the scene's preview; return it by its top-left corner."""
    sensor = sensors()[sensor_name]
    info = describe_raster(find_band_file(RAW_DIR / product, sensor.ms[0]))
    size = min(size, info.height, info.width)
    half = size // 2
    row0 = start.row + half if start.row is not None else info.height // 2
    col0 = start.col + half if start.col is not None else info.width // 2

    def clamp(value: int, extent: int) -> int:
        return int(min(max(value, half), extent - (size - half)))

    cols = st.columns(2)
    row = cols[0].slider(
        "Region centre row (MS)",
        half,
        info.height - (size - half),
        clamp(row0, info.height),
        key=key(f"row_{product}_{size}"),
    )
    col = cols[1].slider(
        "Region centre column (MS)",
        half,
        info.width - (size - half),
        clamp(col0, info.width),
        key=key(f"col_{product}_{size}"),
    )
    window = (row - half, col - half, size, size)
    preview = scene_preview(product, sensor_name, tuple(sensor.true_color))
    shown = percentile_stretch(preview.data, nodata=preview.nodata)
    st.caption(
        f"{sensor.description}. Region: {size} x {size} MS pixels from row {window[0]}, column "
        f"{window[1]} ({size * sensor.ratio} x {size * sensor.ratio} PAN pixels)."
    )
    image_grid(
        [
            (
                "Whole scene, reduced; the box is the region",
                outline_window(shown, preview, info.transform, window),
            )
        ],
        columns=1,
    )
    return RegionSettings(size=size, row=window[0], col=window[1])


def _damage(sensor: SensorSpec, start: DamageSettings, key) -> DamageSettings:
    sb = st.sidebar
    bands = [b for group in sensor.ms for b in group.bands]
    choices = ["(first band)", *bands]
    band = sb.selectbox(
        "Band to move",
        choices,
        choices.index(start.band) if start.band in bands else 0,
        key=key("damage_band"),
    )
    percent = sb.slider(
        "Pattern strength (% of the PAN's spread)",
        0.5,
        20.0,
        float(start.stripe_percent),
        0.5,
        key=key("damage_percent"),
    )
    cols = sb.columns(2)
    down = cols[0].number_input(
        "Pattern, cycles/px down",
        -0.5,
        0.5,
        float(start.stripe_frequency[0]),
        0.01,
        key=key("damage_fu"),
    )
    right = cols[1].number_input(
        "Pattern, cycles/px right",
        -0.5,
        0.5,
        float(start.stripe_frequency[1]),
        0.01,
        key=key("damage_fv"),
    )
    shift_down = cols[0].number_input(
        "Shift down (MS px)", -3.0, 3.0, float(start.shift[0]), 0.1, key=key("damage_dy")
    )
    shift_right = cols[1].number_input(
        "Shift right (MS px)", -3.0, 3.0, float(start.shift[1]), 0.1, key=key("damage_dx")
    )
    return DamageSettings(
        percent, (down, right), None if band == choices[0] else band, (shift_down, shift_right)
    )


def _run(product: str, sensor: SensorSpec, config: PipelineConfig, damage_test: bool) -> Result:
    start = time.perf_counter()
    with st.status("Running the pipeline...", expanded=True) as status:
        tile, spec = open_region(RAW_DIR / product, config.region)

        def tell(record: StageRecord, label: str = "") -> None:
            st.write(
                f"{label}**{record.key} {record.title}**: {record.outcome.status}. "
                f"{record.outcome.summary}"
            )

        run = run_pipeline(tile, spec, config, progress=tell)
        test = None
        if damage_test:
            st.write("Damage test: damaging the region and running the chain twice more...")
            test = run_damage_test(
                tile,
                spec,
                config,
                clean=run,
                progress=lambda label, record: (
                    tell(record, f"[{label}] ") if record.key in ("S2", "S4") else None
                ),
            )
        seconds = time.perf_counter() - start
        status.update(label=f"Finished in {seconds:.0f} s", state="complete", expanded=False)
    return Result(product, config, damage_test, run, test, seconds)


def _show(result: Result) -> None:
    run = result.run
    st.subheader("What each stage found")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Stage": f"{s.key} {s.title}",
                    "Branch": s.branch,
                    "Result": s.outcome.status,
                    "Finding": s.outcome.summary,
                    "Seconds": round(s.seconds, 1),
                }
                for s in run.stages
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={"Finding": st.column_config.TextColumn(width="large")},
    )
    st.caption(
        "Stages 2 to 4 change the data only when their measurement asks for it. Stage 6 belongs "
        "to the visual branch: its picture is for people, and no stage measures it."
    )

    st.subheader("Products")
    panels = overview_panels(run)
    image_grid(panels[:3], columns=3)
    image_grid(panels[3:], columns=3)
    st.markdown(
        "**Detail at full resolution** (one image pixel per screen pixel, the region's "
        "busiest crop)"
    )
    st.html(pixel_exact_row(zoom_panels(run)))

    st.subheader("Checks")
    st.pyplot(checks_figure(run), width="stretch")
    st.caption(
        "Left: the PAN's spectrum, with any periodic pattern found circled. Right: each band's "
        "measured shift with its uncertainty; orange beyond the dashed limit."
    )

    st.subheader("Scores")
    _scores(run)

    if result.test is not None:
        _damage_section(result.test)
    _downloads(result)


def _scores(run: PipelineRun) -> None:
    rows = pd.DataFrame(score_rows(run))
    rows.columns = ["Scale", "Score", "Meaning", "Best", "Interpolated", "Sharpened"]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ("Interpolated", "Sharpened")
        },
    )
    st.caption(
        "Reduced: a degraded copy of the region is sharpened, and the delivered MS image is the "
        "right answer. Full: the product itself, checked without an answer."
    )


def _damage_section(test: DamageTest) -> None:
    st.subheader("Damage and repair")
    d = test.clean.config.damage
    st.markdown(
        f"A periodic pattern of {d.stripe_percent:g}% of the PAN's spread was added, and the band "
        f"`{test.band}` moved by {d.shift[0]:+g} (down) and {d.shift[1]:+g} (right) MS pixels. "
        "The pipeline found:"
    )
    for key in ("S2", "S4"):
        st.markdown(f"* {test.repaired.stage(key).outcome.summary}")
    st.html(pixel_exact_row(damage_panels(test)))
    table = pd.DataFrame(test.scores).T.reset_index(names="Against the clean result")
    st.dataframe(
        table,
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in table.columns[1:]},
    )


def _downloads(result: Result) -> None:
    run = result.run
    tile = run.tile
    place = {"transform": tile.pan.transform, "crs": tile.pan.crs}

    def sharpened() -> bytes:
        stack, names = all_bands(tile, run.results.get("sharpened"), run.results.get("fine_bands"))
        return geotiff_bytes(Raster(stack.astype(np.float32), tuple(names), **place))

    def vegetation() -> bytes:
        index = run.results.get("ndvi").astype(np.float32)
        return geotiff_bytes(Raster(index, ("ndvi",), **place))

    st.subheader("Save")
    cols = st.columns(3)
    cols[0].download_button(
        "Sharpened bands (GeoTIFF)", sharpened, file_name="sharpened.tif", mime="image/tiff"
    )
    cols[1].download_button("NDVI (GeoTIFF)", vegetation, file_name="ndvi.tif", mime="image/tiff")
    cols[2].download_button(
        "Picture (PNG, display only)",
        lambda: encode_image(to_uint8(run.results.get("picture")), ".png"),
        file_name="picture.png",
        mime="image/png",
    )
    if st.button("Save run to experiments/results"):
        folder = (
            EXPERIMENTS_DIR / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_pipeline_{tile.sensor}"
        )
        report = save_run(run, folder, product=result.product, test=result.test)
        st.success(
            f"Saved to {folder} (report, figures, scores, settings and products). The "
            f"Experiments page shows it; the report is {report.name}."
        )
