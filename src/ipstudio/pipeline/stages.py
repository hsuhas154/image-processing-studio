"""The eight stages of the analysis-ready pipeline.

Stages 2 to 4 are corrections. Each measures its defect first and acts only when that is needed
(see :class:`~ipstudio.pipeline.config.CorrectionSettings`): every operation costs something, a
filter loses detail and resampling softens, so doing nothing is the right answer for good data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.evaluation.wald import (
    ReducedPair,
    evaluate_full,
    evaluate_reduced,
    ndvi,
    ndvi_error,
    reduce_pair,
)
from ipstudio.features.alignment import align_bands, find_shifts
from ipstudio.features.matching import match_descriptors
from ipstudio.features.sift import sift
from ipstudio.frequency.highboost import EmphasisFilter, enhance
from ipstudio.frequency.interference import remove_interference
from ipstudio.frequency.notch import detect_periodic_peaks
from ipstudio.fusion.pansharpening import pansharpen
from ipstudio.fusion.resolution import Geometry, degrade_to_ms, estimate_blur, nyquist_gain
from ipstudio.fusion.scenes import DeblurCorrection
from ipstudio.io.metadata import reflectance
from ipstudio.pipeline.chain import Branch, Outcome, Stage, StageView, Status
from ipstudio.pipeline.config import PipelineConfig, Policy
from ipstudio.restoration.degradation import Blur
from ipstudio.restoration.noise import power_law_spectrum, spectral_noise_sigma
from ipstudio.restoration.wiener import wiener_filter
from ipstudio.visualization.display import linear_stretch, percentile_limits

__all__ = ["STAGES", "Trial", "all_bands", "keypoints_recovered"]

PLAIN = "Interpolated MS"


@dataclass(frozen=True)
class Trial:
    """The same sharpening on a degraded pair, whose right answer is the original MS image."""

    pair: ReducedPair
    sharpened: np.ndarray
    interpolated: np.ndarray


def _decide(policy: Policy, needed: bool) -> tuple[bool, Status]:
    """Return whether to correct, and the status when nothing is corrected."""
    if policy == "always" or (policy == "auto" and needed):
        return True, "corrected"
    return False, "left alone" if needed else "not needed"


class Inspect(Stage):
    """Read digital numbers, look at their range and convert them to reflectance."""

    key, title = "S1", "Inspect"
    question = "Is the data's range used, and is any of it saturated or missing?"
    needs = ("tile",)
    gives = ("pan", "ms", "fine_bands")

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Describe every band, then convert."""
        tile = data["tile"]
        numbers = {}
        for raster in (tile.pan, tile.ms):
            stack = np.atleast_3d(raster.data)
            values = np.atleast_3d(reflectance(raster))
            for b, name in enumerate(raster.band_names):
                band = stack[:, :, b]
                top = band.max()
                numbers[name] = {
                    "lowest": float(band.min()),
                    "highest": float(top),
                    "levels": int(np.unique(band).size),
                    "at_highest_percent": float(100 * np.mean(band == top)),
                    "mean_reflectance": float(values[:, :, b].mean()),
                }
        data["pan"] = np.squeeze(reflectance(tile.pan))
        data["ms"] = np.atleast_3d(reflectance(tile.ms))
        data["fine_bands"] = reflectance(tile.hr_bands) if tile.hr_bands is not None else None
        saturated = max(n["at_highest_percent"] for n in numbers.values())
        fewest = min(n["levels"] for n in numbers.values())
        return Outcome(
            "done",
            f"{len(numbers)} bands with at least {fewest} different levels; at most "
            f"{saturated:.2f}% of a band sits at its highest value.",
            numbers,
        )


class Stripes(Stage):
    """Look for periodic interference in the PAN's spectrum and subtract it.

    A pattern must stand out from the scene's own spectrum. With periods of a few pixels that
    takes an amplitude of 0.2 to 4% of the PAN's spread; with periods of about 50 pixels, where
    the scene itself is strongest, even 12% can go unnoticed.
    """

    key, title = "S2", "Stripes"
    question = "Does the PAN carry a periodic pattern from the instrument?"
    needs = ("pan",)
    gives = ("pan", "pan_as_delivered", "peaks")

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Detect spectral spikes, measure their amplitude and decide."""
        pan = data["pan"]
        settings = config.corrections
        peaks = detect_periodic_peaks(pan)
        data["pan_as_delivered"], data["peaks"] = pan, peaks
        if not peaks:
            return Outcome(
                "not needed", "No periodic pattern stands out from the scene.", {"patterns": 0}
            )
        removal = remove_interference(pan, peaks, radius=0.01)
        amplitude = 100.0 * float(removal.model.amplitudes().max()) / float(pan.std())
        act, status = _decide(settings.stripes, amplitude >= settings.stripe_percent)
        numbers = {
            "patterns": len(peaks),
            "amplitude_percent": amplitude,
            "frequencies": [list(f) for f in removal.centers],
            "period_px": [1.0 / float(np.hypot(*f)) for f in removal.centers],
        }
        found = (
            f"{len(peaks)} pattern{'s' if len(peaks) > 1 else ''}, the strongest with an amplitude "
            f"of {amplitude:.2f}% of the "
            f"PAN's spread and a period of {numbers['period_px'][0]:.2f} pixels"
        )
        if act:
            # An instrument's pattern has the same strength everywhere, so the fitted one is
            # subtracted as it is. Only clipped images need weights that follow the content.
            clipped = removal.clip.clipped
            data["pan"] = (
                removal.apply(pan) if clipped else pan - removal.model.pattern((0, 0, *pan.shape))
            )
            return Outcome(status, f"Removed {found}.", numbers)
        reason = (
            f"below the {settings.stripe_percent:g}% that matters"
            if status == "not needed"
            else "left in place as the settings ask"
        )
        return Outcome(status, f"Found {found}: {reason}.", numbers)


class Blurring(Stage):
    """Measure the blur between PAN and MS, and try whether deblurring the PAN helps."""

    key, title = "S3", "Blur"
    question = "How blurred are the images, and does deblurring the PAN help?"
    needs = ("tile", "sensor", "pan", "ms")
    gives = ("pan", "geometry", "deblurring")

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Deblur only when a trial sharpening gets better."""
        tile, sensor, pan, ms = data["tile"], data["sensor"], data["pan"], data["ms"]
        settings = config.corrections
        offset = tile.ms_center_offset_pan_px
        geometry, explained = _measure_geometry(pan, ms, tile.ratio, offset)
        gain = nyquist_gain(geometry.sigma, tile.ratio)
        numbers = {
            "blur_pan_px": geometry.sigma,
            "contrast_at_ms_nyquist": gain,
            "pan_explained_percent": 100.0 * explained,
        }
        text = (
            f"The MS image is the PAN blurred by {geometry.sigma:.2f} PAN pixels ({gain:.3f} of "
            "the contrast is left at its finest period)."
        )
        data["geometry"] = geometry
        mtf = sensor.mtf
        if mtf.pan is None:
            return Outcome("not needed", f"{text} The PAN's own blur is unknown.", numbers)
        if mtf.restored and settings.deblur != "always":
            return Outcome("not needed", f"{text} The delivered PAN is already deblurred.", numbers)

        # The noise level and the scene's spectrum are kept, so a whole scene can get the same
        # filter block by block.
        blur = Blur.from_mtf(mtf.pan)
        noise = spectral_noise_sigma(pan, blur)
        deblurring = DeblurCorrection(blur, noise, power_law_spectrum(pan, blur, noise))
        restored = wiener_filter(pan, blur, noise_sigma=noise, signal_spectrum=deblurring.spectrum)
        new_geometry, _ = _measure_geometry(restored, ms, tile.ratio, offset)
        before = _trial_scores(pan, ms, geometry, config)
        after = _trial_scores(restored, ms, new_geometry, config)
        change = 100.0 * (after[0] - before[0]) / before[0]
        better = change <= -settings.deblur_gain_percent and after[1] <= before[1]
        numbers |= {
            "trial_ergas": [before[0], after[0]],
            "trial_consistency": [before[1], after[1]],
        }
        act, status = _decide(settings.deblur, better)
        trial = (
            f"deblurring it changes the error of sharpening by {change:+.1f}% (ERGAS "
            f"{before[0]:.2f} to {after[0]:.2f}) and consistency from {before[1]:.2f} to "
            f"{after[1]:.2f}"
        )
        if act:
            data["pan"], data["geometry"] = restored, new_geometry
            data["deblurring"] = deblurring
            return Outcome(status, f"{text} The PAN was deblurred: {trial}.", numbers)
        return Outcome(status, f"{text} The PAN was not deblurred: {trial}.", numbers)


class Align(Stage):
    """Measure the position of every band and move those that are off."""

    key, title = "S4", "Align"
    question = "Do all bands and the PAN show the same ground in the same pixel?"
    needs = ("tile", "pan", "ms", "geometry")
    gives = ("ms", "geometry", "alignment")

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Correct shifts that are large enough and certain."""
        tile, pan, ms, geometry = data["tile"], data["pan"], data["ms"], data["geometry"]
        settings = config.corrections
        names = tile.ms.band_names
        low = degrade_to_ms(pan, geometry)
        # "always" corrects whatever is certain, however small.
        threshold = 0.0 if settings.alignment == "always" else settings.shift_px
        found = find_shifts(low, ms, threshold=threshold)
        data["alignment"] = found
        measured = {
            name: None
            if shift is None
            else {"down": shift.dy, "right": shift.dx, "error": shift.error}
            for name, shift in zip(names, found.bands, strict=True)
        }
        numbers = {
            "bands": measured,
            "corrected": {
                name: list(move)
                for name, move in zip(names, found.corrections, strict=True)
                if any(move)
            },
        }
        sizes = {n: s.size for n, s in zip(names, found.bands, strict=True) if s is not None}
        if not sizes:
            return Outcome("not needed", "The bands are too different to compare.", numbers)
        worst = max(sizes, key=sizes.get)
        text = f"Largest shift: {worst}, {sizes[worst]:.2f} MS pixels"
        act, status = _decide(settings.alignment, found.needed)
        if act and found.needed:
            moved = align_bands(ms, found.corrections)
            data["ms"] = moved
            data["geometry"] = _measure_geometry(
                pan, moved, tile.ratio, tile.ms_center_offset_pan_px
            )[0]
            return Outcome(
                "corrected", f"{text}. Moved back: {', '.join(numbers['corrected'])}.", numbers
            )
        reason = (
            "left in place as the settings ask"
            if status == "left alone"
            else f"below the {threshold:g} that matters"
        )
        return Outcome(
            status if status != "corrected" else "not needed", f"{text}: {reason}.", numbers
        )


class Sharpen(Stage):
    """Pan-sharpen the MS bands, and a degraded pair as a test with a known answer."""

    key, title = "S5", "Sharpen"
    question = "What do the bands look like at the PAN's resolution?"
    needs = ("pan", "ms", "geometry")
    gives = ("sharpened", "interpolated", "trial")

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Sharpen with the configured method."""
        pan, ms, geometry = data["pan"], data["ms"], data["geometry"]
        settings = config.sharpening
        sharpened = pansharpen(pan, ms, geometry, settings.method, strength=settings.strength)
        negative = 100.0 * float(np.mean(sharpened < 0))
        data["sharpened"] = np.maximum(sharpened, 0.0)
        data["interpolated"] = _interpolate(pan, ms, geometry)
        data["trial"] = _trial(pan, ms, geometry, config)
        height, width = pan.shape
        return Outcome(
            "done",
            f"{ms.shape[2]} bands brought to {height} x {width} pixels with "
            f"{settings.method!r}, {geometry.ratio} times finer than delivered. Overshoot below "
            f"zero beside bright edges ({negative:.3f}% of the values) was set to 0.",
            {
                "method": settings.method,
                "strength": settings.strength,
                "negative_percent": negative,
            },
        )


class Present(Stage):
    """Make the picture for people: natural colours, stretched and high-boosted."""

    key, title = "S6", "Present"
    question = "What is the best image for a person to look at?"
    branch = Branch.VISUAL
    needs = ("tile", "sensor", "sharpened", "fine_bands")
    gives = ("picture",)

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Stretch, then boost fine detail in the luminance only."""
        settings = config.visual
        colours = data["sensor"].true_color
        stack, names = all_bands(data["tile"], data["sharpened"], data["fine_bands"])
        rgb = stack[:, :, [names.index(c) for c in colours]]
        limits = percentile_limits(
            rgb, settings.clip_percent, 100 - settings.clip_percent, per_band=True
        )
        picture = linear_stretch(rgb, *limits)
        boost = EmphasisFilter.highboost("gaussian", settings.cutoff, settings.boost)
        picture = np.clip(enhance(picture, boost.transfer, pad=boost.reach()), 0.0, 1.0)
        data["picture"] = picture
        return Outcome(
            "done",
            f"{', '.join(colours)} stretched to their middle {100 - 2 * settings.clip_percent:g}% "
            f"and boosted by {settings.boost:g} beyond {settings.cutoff:g} cycles per pixel. For "
            "display only.",
            {"bands": list(colours), "boost": settings.boost, "cutoff": settings.cutoff},
        )


class Use(Stage):
    """See what the product is good for: vegetation index and detectable features."""

    key, title = "S7", "Use"
    question = "Does sharpening help what comes after: vegetation maps and matching?"
    needs = ("tile", "sharpened", "fine_bands", "trial")
    gives = ("ndvi",)

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Compute NDVI, and count the keypoints of the right answer that are found again."""
        trial, names = data["trial"], list(data["tile"].ms.band_names)
        stack, all_names = all_bands(data["tile"], data["sharpened"], data["fine_bands"])
        index = ndvi(stack, all_names)
        data["ndvi"] = index
        truth = trial.pair.reference
        plain = keypoints_recovered(truth, trial.interpolated)
        sharp = keypoints_recovered(truth, trial.sharpened)
        numbers = {
            "keypoints_recovered_percent": {"interpolated": plain, "sharpened": sharp},
            "ndvi_mean": float(index.mean()),
        }
        text = (
            f"In the test with a known answer, {sharp:.0f}% of its keypoints are found again "
            f"after sharpening, {plain:.0f}% without."
        )
        errors = [ndvi_error(truth, x, names) for x in (trial.interpolated, trial.sharpened)]
        if errors[0] is not None:
            numbers["ndvi_error"] = {"interpolated": errors[0], "sharpened": errors[1]}
            text += f" The NDVI error is {errors[1]:.3f}, {errors[0]:.3f} without."
        else:
            text += " NDVI comes from bands delivered at full resolution."
        return Outcome("done", text, numbers)


class Score(Stage):
    """Measure the result: against a known answer, and for consistency with the delivery."""

    key, title = "S8", "Score"
    question = "How good is the product, in numbers?"
    needs = ("tile", "pan", "ms", "geometry", "sharpened", "interpolated", "trial")
    gives = ("scores",)

    def run(self, data: StageView, config: PipelineConfig) -> Outcome:
        """Score the result and plain interpolation the same way."""
        trial, names = data["trial"], data["tile"].ms.band_names
        pan, ms, geometry = data["pan"], data["ms"], data["geometry"]
        scores = {
            "reduced": {
                "interpolated": evaluate_reduced(trial.pair, trial.interpolated, names),
                "sharpened": evaluate_reduced(trial.pair, trial.sharpened, names),
            },
            "full": {
                "interpolated": evaluate_full(pan, ms, data["interpolated"], geometry),
                "sharpened": evaluate_full(pan, ms, data["sharpened"], geometry),
            },
        }
        data["scores"] = scores
        before, after = (scores["reduced"][k] for k in ("interpolated", "sharpened"))
        full = scores["full"]["sharpened"]
        return Outcome(
            "done",
            f"ERGAS {after['ERGAS']:.2f} against {before['ERGAS']:.2f} for plain interpolation, "
            f"spectral angle {after['SAM']:.2f} against {before['SAM']:.2f} degrees; "
            f"fine detail correlates {full['detail']:.3f} with the PAN's, and degrading the result "
            f"gives the delivered image back with an ERGAS of {full['consistency']:.2f}.",
            scores,
        )


STAGES: tuple[Stage, ...] = (
    Inspect(),
    Stripes(),
    Blurring(),
    Align(),
    Sharpen(),
    Present(),
    Use(),
    Score(),
)


def _measure_geometry(pan, ms, ratio: int, offset) -> tuple[Geometry, float]:
    """Blur between PAN and MS as a geometry, and the share of the PAN the bands explain."""
    found = estimate_blur(pan, ms, ratio, offset)
    return Geometry(ratio, offset, found.sigma), found.explained


def _sharpen(pan, ms, geometry: Geometry, config: PipelineConfig) -> np.ndarray:
    """Sharpened reflectances. They cannot be negative: an NDVI of such values is nonsense."""
    settings = config.sharpening
    fused = pansharpen(pan, ms, geometry, settings.method, strength=settings.strength)
    return np.maximum(fused, 0.0)


def _interpolate(pan, ms, geometry: Geometry) -> np.ndarray:
    return np.maximum(pansharpen(pan, ms, geometry, PLAIN), 0.0)


def _trial(pan, ms, geometry: Geometry, config: PipelineConfig) -> Trial:
    pair = reduce_pair(pan, ms, geometry)
    return Trial(
        pair,
        _sharpen(pair.pan, pair.ms, pair.geometry, config),
        _interpolate(pair.pan, pair.ms, pair.geometry),
    )


def _trial_scores(pan, ms, geometry: Geometry, config: PipelineConfig) -> tuple[float, float]:
    """ERGAS of the reduced pair, and consistency at full resolution."""
    trial = _trial(pan, ms, geometry, config)
    full = evaluate_full(pan, ms, _sharpen(pan, ms, geometry, config), geometry)
    return evaluate_reduced(trial.pair, trial.sharpened)["ERGAS"], full["consistency"]


def all_bands(tile, sharpened: np.ndarray, fine: np.ndarray | None) -> tuple[np.ndarray, list]:
    """All bands at the PAN's resolution: those delivered so, then the sharpened ones."""
    names = list(tile.ms.band_names)
    if fine is None:
        return sharpened, names
    return np.dstack([fine, sharpened]), [*tile.hr_bands.band_names, *names]


def keypoints_recovered(truth: np.ndarray, image: np.ndarray, tolerance: float = 1.5) -> float:
    """Percentage of the truth's SIFT keypoints matched within ``tolerance`` pixels in an image."""
    a, b = (sift(x.mean(axis=2)) for x in (truth, image))
    if len(a) == 0:
        return 0.0
    ia, ib = match_descriptors(a.descriptors, b.descriptors)
    close = np.hypot(*(a.xy[ia] - b.xy[ib]).T) <= tolerance
    return 100.0 * float(close.sum()) / len(a)
