"""The analysis-ready pipeline on a made-up product whose defects are known."""

import json
from dataclasses import replace

import numpy as np
import pytest
import rasterio
import yaml
from affine import Affine

from ipstudio.core.config import ConfigError, from_dict
from ipstudio.core.types import Raster
from ipstudio.frequency.interference import fit_sinusoids
from ipstudio.fusion.resolution import Geometry, degrade_to_ms
from ipstudio.io.raster_io import write_geotiff
from ipstudio.pipeline import __main__ as cli
from ipstudio.pipeline.chain import Branch, BranchError, Outcome, Stage, Workspace, check_chain
from ipstudio.pipeline.config import PipelineConfig, RegionSettings, load_pipeline_config
from ipstudio.pipeline.damage import damage_tile, run_damage_test
from ipstudio.pipeline.runner import open_region, run_pipeline
from ipstudio.pipeline.stages import STAGES
from ipstudio.spatial.filters import gaussian_blur

BANDS = ["red", "green", "blue", "nir"]
SENSOR = {
    "description": "made up",
    "pan": {"pattern": "pan.tif", "bands": ["pan"]},
    "ms": [{"pattern": "ms.tif", "bands": BANDS}],
    "ratio": 2,
    "pan_resolution_m": 1.0,
    "ms_resolution_m": 2.0,
    "radiometry": {"method": "fixed", "gain": 1.0e-4, "offset": 0.0},
    "nodata": 0.0,
    "true_color": ["red", "green", "blue"],
    "false_color": ["nir", "red", "green"],
    "mtf": {"pan": 0.3, "restored": True},
}
REGION = RegionSettings(size=256)


@pytest.fixture(scope="module")
def product(tmp_path_factory):
    """A delivered product of 280 x 280 MS pixels, with missing data along one side."""
    rng = np.random.default_rng(3)
    size = (560, 560)
    common, own, plants = (
        sum(gaussian_blur(rng.normal(size=size), s) * s for s in (0.8, 2.0, 5.0)) for _ in range(3)
    )
    scene = np.dstack(
        [
            1500 + 200 * common + 40 * own,
            1400 + 180 * common - 20 * own,
            1200 + 150 * common + 30 * own,
            3000 + 250 * plants - 120 * common,
        ]
    )
    pan = scene @ np.array([0.4, 0.4, 0.15, 0.05])
    ms = degrade_to_ms(scene, Geometry(2, (0.0, 0.0), 1.0))
    pan[:, :8], ms[:, :4] = 0, 0
    folder = tmp_path_factory.mktemp("product")
    for name, data, bands, pixel in (("pan", pan, ["pan"], 1.0), ("ms", ms, BANDS, 2.0)):
        raster = Raster(
            np.round(data),
            tuple(bands),
            transform=Affine(pixel, 0, 5000, 0, -pixel, 9000),
            crs="EPSG:32631",
        )
        write_geotiff(folder / f"{name}.tif", raster, dtype="uint16")
    (folder / "sensors.yaml").write_text(yaml.safe_dump({"sensors": {"made_up": SENSOR}}))
    return folder


@pytest.fixture(scope="module")
def region(product):
    return open_region(product, replace(REGION, row=10, col=12), product / "sensors.yaml")


@pytest.fixture(scope="module")
def config():
    """A fine pattern: this small image is too rich in texture to notice a slow one."""
    settings = load_pipeline_config()
    damage = replace(settings.damage, stripe_frequency=(0.31, 0.22))
    return replace(settings, region=REGION, damage=damage)


@pytest.fixture(scope="module")
def clean(region, config):
    return run_pipeline(*region, config)


# --- the two branches -----------------------------------------------------------------------


class _Show(Stage):
    key, title, question, branch = "A", "show", "", Branch.VISUAL
    needs, gives = ("image",), ("picture",)

    def run(self, data, config):
        data["picture"] = data["image"] * 2
        return Outcome("done", "")


class _Measure(Stage):
    key, title, question = "B", "measure", ""
    needs = ("picture",)

    def run(self, data, config):
        return Outcome("done", str(data["picture"]))


def test_nothing_is_measured_on_a_picture():
    with pytest.raises(BranchError):
        check_chain([_Show(), _Measure()], ["image"])
    results = Workspace()
    results.put("picture", 1.0, Branch.VISUAL, "show")
    assert results.get("picture") == 1.0
    with pytest.raises(BranchError):
        results.get("picture", Branch.QUANTITATIVE)


def test_the_chain_is_sound_and_needs_its_order():
    check_chain(STAGES, ("tile", "sensor"))
    with pytest.raises(ValueError, match="nothing makes first"):
        check_chain(STAGES[::-1], ("tile", "sensor"))


def test_stages_see_only_what_they_declared(region, config):
    class Curious(Stage):
        key, title, question = "C", "curious", ""

        def run(self, data, config):
            return Outcome("done", str(data["tile"]))

    with pytest.raises(KeyError, match="did not declare"):
        run_pipeline(*region, config, stages=(Curious(),))


# --- a clean product ------------------------------------------------------------------------


def test_good_data_is_left_alone(clean):
    assert [s.key for s in clean.stages] == [f"S{k}" for k in range(1, 9)]
    for key in ("S2", "S3", "S4"):
        assert clean.stage(key).outcome.status == "not needed", key
    np.testing.assert_array_equal(clean.results.get("pan"), clean.results.get("pan_as_delivered"))


def test_the_product_is_sharp_and_physical(clean):
    sharpened, index = clean.results.get("sharpened"), clean.results.get("ndvi")
    assert sharpened.shape == (512, 512, 4) and sharpened.min() >= 0
    assert np.abs(index).max() <= 1
    scores = clean.results.get("scores")["reduced"]
    assert scores["sharpened"]["ERGAS"] < 0.8 * scores["interpolated"]["ERGAS"]
    found = clean.stage("S7").outcome.numbers["keypoints_recovered_percent"]
    assert found["sharpened"] > found["interpolated"]
    picture = clean.results.get("picture")
    assert clean.results.branch("picture") is Branch.VISUAL
    assert picture.shape == (512, 512, 3) and 0 <= picture.min() <= picture.max() <= 1


def test_deblurring_has_to_prove_itself(region, config):
    """The same image, said not to be deblurred yet: a trial decides."""
    tile, sensor = region
    raw = replace(sensor, mtf=replace(sensor.mtf, restored=False))
    stage = run_pipeline(tile, raw, config, stages=STAGES[:3]).stage("S3").outcome
    before, after = stage.numbers["trial_ergas"]
    steady = stage.numbers["trial_consistency"][1] <= stage.numbers["trial_consistency"][0]
    assert (stage.status == "corrected") == (after <= 0.99 * before and steady)
    always = replace(config, corrections=replace(config.corrections, deblur="always"))
    forced = run_pipeline(tile, raw, always, stages=STAGES[:3])
    assert forced.stage("S3").outcome.status == "corrected"
    assert forced.results.get("pan").std() > forced.results.get("pan_as_delivered").std()


# --- a damaged product ----------------------------------------------------------------------


def test_damage_is_found_and_repaired(region, config, clean):
    test = run_damage_test(*region, config, clean=clean)
    stripes = test.repaired.stage("S2").outcome
    assert stripes.status == "corrected"
    assert stripes.numbers["frequencies"][0] == pytest.approx([0.31, 0.22], abs=1e-3)
    assert stripes.numbers["amplitude_percent"] == pytest.approx(8.0, abs=0.5)
    moved = test.repaired.stage("S4").outcome.numbers["corrected"]
    assert list(moved) == ["red"] and moved["red"] == pytest.approx([0.6, -0.4], abs=0.06)
    off, on = test.scores["not corrected"], test.scores["corrected"]
    assert on["ERGAS"] < 0.25 * off["ERGAS"]
    assert on["displaced band PSNR"] > off["displaced band PSNR"] + 10
    assert test.ignored.stage("S2").outcome.status == "left alone"
    assert test.ignored.stage("S4").outcome.status == "left alone"


def test_small_defects_are_reported_not_corrected(region, config):
    """Below the thresholds, a correction would cost more than it gives."""
    small = replace(config.damage, stripe_percent=3.0, shift=(0.1, 0.0))
    tolerant = replace(config, corrections=replace(config.corrections, stripe_percent=5.0))
    run = run_pipeline(damage_tile(region[0], small), region[1], tolerant, stages=STAGES[:4])
    stripes = run.stage("S2").outcome
    assert stripes.status == "not needed" and stripes.numbers["patterns"] == 1
    assert run.stage("S4").outcome.numbers["corrected"] == {}


def test_damage_settings_are_checked(region, config):
    with pytest.raises(ValueError, match=r"damage\.band"):
        damage_tile(region[0], replace(config.damage, band="swir1"))


# --- settings, regions and the command line ----------------------------------------------------


def test_the_settings_file_holds_the_defaults():
    assert load_pipeline_config() == PipelineConfig()


@pytest.mark.parametrize(
    "bad",
    [
        {"corrections": {"stripes": "sometimes"}},
        {"sharpening": {"method": "magic"}},
        {"region": {"row": 3}},
        {"visual": {"boost": 0.5}},
        {"colour": {}},
    ],
)
def test_bad_settings_are_refused(bad):
    with pytest.raises((ConfigError, ValueError)):
        from_dict(PipelineConfig, bad)


def test_regions(product, tmp_path):
    sensors = product / "sensors.yaml"
    centre, _ = open_region(product, REGION, sensors)
    assert centre.ms_window == (12, 12, 256, 256)
    with pytest.raises(ValueError, match="missing data"):
        open_region(product, replace(REGION, row=0, col=0), sensors)
    with pytest.raises(ValueError, match="leaves the MS image"):
        open_region(product, replace(REGION, row=100, col=12), sensors)
    with pytest.raises(ValueError, match="none of the known sensors"):
        open_region(tmp_path, REGION, sensors)


def test_command_line_writes_a_complete_run(product, tmp_path, monkeypatch, capsys):
    region = lambda folder, settings: open_region(folder, settings, product / "sensors.yaml")  # noqa: E731
    monkeypatch.setattr(cli, "open_region", region)
    options = ["--size", "256", "--damage-test", "--full-scene", "--out", str(tmp_path)]
    assert cli.main([str(product), *options]) == 0
    assert "S8 Score: done" in capsys.readouterr().out
    folder = next(tmp_path.glob("*_pipeline_made_up"))
    report = (folder / "report.md").read_text(encoding="utf-8")
    for figure in ("overview", "zoom", "checks", "damage_test"):
        assert f"figures/{figure}.png" in report
        assert (folder / "figures" / f"{figure}.png").stat().st_size > 10_000
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert len(record["stages"]) == 8 and record["scene"]["made"]
    assert list(record["damage_test"]["found"]["alignment"]) == ["red"]

    with rasterio.open(folder / "products" / "sharpened.tif") as image:
        assert image.descriptions == tuple(BANDS) and image.crs.to_epsg() == 32631
        assert image.transform == Affine(1, 0, 5024, 0, -1, 8976)
        piece = image.read()
    with rasterio.open(folder / "products" / "scene.tif") as scene:
        assert scene.shape == (560, 560)
        whole = scene.read()[:, 24:536, 24:536] / 1e4
    assert np.abs(whole - piece).mean() < 0.03 * piece.std()
    # The saved settings repeat the run.
    again = from_dict(PipelineConfig, yaml.safe_load((folder / "config.yaml").read_text()))
    assert again.region.size == 256
    assert (again.region.row, again.region.col) == tuple(record["ms_window"][:2])
    assert cli.main([str(tmp_path / "nowhere")]) == 2


STRIPED = (0.31, 0.22)  # cycles per pixel, fine enough to stand out from this small scene


@pytest.fixture(scope="module")
def striped_product(product, tmp_path_factory):
    """The same product with stripes in its PAN, and a PAN the sensor did not deblur."""
    folder = tmp_path_factory.mktemp("striped")
    with rasterio.open(product / "pan.tif") as image:
        pan, profile = image.read(1).astype(np.float64), image.profile
    rows, cols = np.indices(pan.shape)
    stripes = 0.06 * pan[:, 8:].std() * np.cos(2 * np.pi * (STRIPED[0] * rows + STRIPED[1] * cols))
    pan = np.where(pan > 0, np.round(pan + stripes), 0)
    with rasterio.open(folder / "pan.tif", "w", **profile) as image:
        image.write(pan.astype("uint16"), 1)
    (folder / "ms.tif").write_bytes((product / "ms.tif").read_bytes())
    sensor = {**SENSOR, "mtf": {"pan": 0.3, "restored": False}}
    (folder / "sensors.yaml").write_text(yaml.safe_dump({"sensors": {"made_up": sensor}}))
    return folder, 0.06 * pan[:, 8:].std() * 1e-4


def test_whole_scenes_get_the_regions_corrections(striped_product, tmp_path, monkeypatch, capsys):
    product, amplitude = striped_product
    region = lambda folder, settings: open_region(folder, settings, product / "sensors.yaml")  # noqa: E731
    monkeypatch.setattr(cli, "open_region", region)
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump({"corrections": {"deblur": "always"}}))
    options = ["--size", "256", "--full-scene", "--config", str(settings), "--out", str(tmp_path)]
    assert cli.main([str(product), *options]) == 0
    out = capsys.readouterr().out
    assert "S2 Stripes: corrected" in out and "S3 Blur: corrected" in out
    record = json.loads(next(tmp_path.glob("*_pipeline_made_up/run.json")).read_text())
    scene = record["scene"]
    assert scene["made"] and scene["deblurred"] and "stripes removed" in scene["summary"]
    np.testing.assert_allclose(scene["stripes"]["frequencies"][0], STRIPED, atol=1e-4)
    folder = next(tmp_path.glob("*_pipeline_made_up"))
    with rasterio.open(folder / "products" / "sharpened.tif") as image:
        piece = image.read()
    with rasterio.open(folder / "products" / "scene.tif") as image:
        whole = image.read().astype(np.float64) / 1e4
    # Inside the region the scene is the region's own product, corrections included.
    inside = whole[:, 24:536, 24:536]
    assert np.abs(inside - piece).mean() < 0.03 * piece.std()
    # And no band of the whole scene keeps the stripes.
    for band in whole:
        model = fit_sinusoids(band[:, 8:], [STRIPED], nodata=0.0)
        assert model.amplitudes()[0, 0] < 0.1 * amplitude


def test_the_command_line_repeats_the_settings():
    from ipstudio.pipeline.config import SharpeningSettings, command_line

    base = PipelineConfig()
    assert (
        command_line("scene", base, defaults=base) == "python -m ipstudio.pipeline data/raw/scene"
    )
    placed = replace(base, region=RegionSettings(size=256, row=10, col=20))
    method = replace(placed, sharpening=SharpeningSettings(method="PCA + a trous"))
    assert command_line("scene", method, damage_test=True, defaults=base) == (
        "python -m ipstudio.pipeline data/raw/scene --window 10 20 --size 256 "
        "--method 'PCA + a trous' --damage-test"
    )
    stronger = replace(placed, sharpening=SharpeningSettings(strength=1.2))
    assert command_line("scene", stronger, defaults=base).endswith(
        "--size 256 --config pipeline_settings.yaml"
    )
