import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from ipstudio.frequency.fft_engine import combine_magnitude_phase, fft2
from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.frequency.highboost import EmphasisFilter
from ipstudio.visualization.display import fit_for_display
from ipstudio.visualization.spectra import (
    filtering_figure,
    phase_image,
    radial_profile,
    response_figure,
    spectrum_image,
    transfer_image,
)


def test_spectrum_image_is_centred_and_scaled(rng):
    image = rng.normal(size=(64, 48)) + 100
    shown = spectrum_image(fft2(image))
    assert shown.shape == (64, 48) and shown.min() == 0.0 and shown.max() == 1.0
    assert np.unravel_index(shown.argmax(), shown.shape) == (32, 24)  # DC at the centre
    assert phase_image(fft2(image)).min() >= 0.0 and phase_image(fft2(image)).max() <= 1.0


def test_transfer_image_keeps_true_scale():
    hb = EmphasisFilter.highboost("gaussian", 0.1, 3.0).transfer((32, 32))
    shown = transfer_image(hb)
    assert shown[16, 16] == pytest.approx(1 / 3)  # DC gain 1 of a maximum gain 3
    lp = transfer_image(FilterSpec("lowpass", "gaussian", 0.1).transfer((32, 32)))
    assert lp[16, 16] == 1.0


def test_radial_profile_and_figures():
    spec = FilterSpec("lowpass", "butterworth", 0.1, 2)
    d, h = radial_profile(spec.response, 100)
    assert d[0] == 0.0 and h[0] == 1.0 and d[-1] == pytest.approx(np.sqrt(0.5))
    fig = response_figure({"Butterworth n=2": spec.response})
    assert fig.axes[0].get_lines()[0].get_label() == "Butterworth n=2"
    image = np.random.default_rng(0).normal(size=(40, 40))
    out = apply_transfer(image, spec.transfer)
    fig = filtering_figure(image, fft2(image), spec.transfer((40, 40)), out, title="t")
    assert len(fig.axes) == 5  # four panels and a colour bar


def test_phase_carries_structure(rng):
    """Swap demo on two textures with similar spectra: the result follows the phase donor."""
    smooth = FilterSpec("lowpass", "gaussian", 0.05).transfer
    a = apply_transfer(rng.normal(size=(128, 128)), smooth)
    b = apply_transfer(rng.normal(size=(128, 128)), smooth)
    mixed = combine_magnitude_phase(b, a)  # magnitude of b, phase of a
    # Expected correlation is pi / 4 (ratio of Rayleigh moments when the magnitudes differ).
    assert np.corrcoef(mixed.ravel(), a.ravel())[0, 1] > 0.7
    assert abs(np.corrcoef(mixed.ravel(), b.ravel())[0, 1]) < 0.2


def test_fit_for_display():
    big = np.ones((3000, 1500, 3))
    small = fit_for_display(big, 1000)
    assert small.shape == (1000, 500, 3) and np.allclose(small, 1.0)
    tiny = np.ones((10, 10))
    assert fit_for_display(tiny) is tiny


def test_square_panels_keep_circles_circular():
    from ipstudio.visualization.spectra import (
        spectrum_panel,
        spectrum_panel_figure,
        square_frequency_grid,
        transfer_panel,
    )

    spec = FilterSpec("highpass", "gaussian", 0.05)
    panel = transfer_panel(spec.transfer, 128)
    assert panel.shape == (128, 128)
    np.testing.assert_allclose(panel, panel.T, atol=1e-12)  # radially symmetric on screen
    centred = np.zeros((90, 160))
    centred[45, 80] = 1.0  # DC of a 90 x 160 centred spectrum
    square = square_frequency_grid(centred, 64)
    assert square.shape == (64, 64)
    assert np.unravel_index(square.argmax(), square.shape) in {
        (31, 31),
        (31, 32),
        (32, 31),
        (32, 32),
    }
    amplitude = np.abs(np.fft.fft2(np.random.default_rng(1).normal(size=(90, 160))))
    shown = spectrum_panel(amplitude, 64)
    assert shown.shape == (64, 64) and shown.min() == 0.0 and shown.max() == 1.0
    fig = spectrum_panel_figure(shown, "t")
    assert fig.axes[0].get_xlabel().startswith("horizontal frequency")


def test_windowed_amplitude_removes_border_cross():
    from ipstudio.frequency.fft_engine import hann_window, windowed_amplitude

    window = hann_window((32, 48))
    assert window.shape == (32, 48) and window[0].max() == 0.0 and window.max() <= 1.0
    ramp = np.tile(np.arange(64.0), (64, 1))  # strong left-right discontinuity when periodic
    plain = np.abs(np.fft.fft2(ramp - ramp.mean()))
    windowed = windowed_amplitude(ramp)
    # Energy along the horizontal-frequency axis (the border artefact) drops sharply.
    assert windowed[0, 10:32].sum() < 0.2 * plain[0, 10:32].sum()
