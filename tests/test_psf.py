"""Direct PSF input contract tests."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

import cubesim
from cubesim._psf import load_psf


def test_set_psf_copies_centers_and_normalizes_array(instrument_data) -> None:
    source = np.zeros((5, 5), dtype=float)
    source[0, 1] = 1.0
    original = source.copy()
    etc = cubesim.Etc(instrument_data)

    etc.set_psf(source, pixel_scale=10 * u.mas)

    assert etc._psf is not None
    assert np.array_equal(source, original)
    assert np.isclose(etc._psf.data.sum(), 1.0)
    assert np.unravel_index(etc._psf.data.argmax(), etc._psf.data.shape) == (2, 2)
    expected = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1.902207761e-7, 9.809694281587807e-1, 0, 5.54340893505e-5],
            [0, 0, 0, 1.61017081762e-5, 0],
            [0, 3.6761206e-9, 1.89577708526932e-2, 0, 1.0712941027e-6],
        ]
    )
    assert np.allclose(etc._psf.data, expected, rtol=1e-11, atol=1e-14)
    assert not etc._psf.data.flags.writeable
    assert etc._psf.pixel_scale == 10 * u.mas


@pytest.mark.parametrize("rotating", [False, True])
def test_full_flux_scales_target_signal_and_shot_noise(instrument_data, rotating):
    etc = _source_etc(instrument_data, rotating=rotating)
    image = np.zeros((5, 5))
    image[0, 1] = 3.0
    etc.set_psf(image, pixel_scale=10 * u.mas)
    normalized = etc.run()

    etc.set_psf(image, pixel_scale=10 * u.mas, full_flux=5.0)
    truncated = etc.run()

    assert truncated.psf.data.sum() == pytest.approx(0.6)
    for actual, reference in [
        (truncated.signals.target, normalized.signals.target),
        (truncated.variances.target, normalized.variances.target),
    ]:
        assert reference.value.max() > 0
        np.testing.assert_allclose(actual.value, reference.value * 0.6, atol=1e-8)
    np.testing.assert_array_equal(truncated.signals.sky, normalized.signals.sky)


def test_full_flux_retains_losses_when_kernel_exceeds_ifu(instrument_data):
    etc = _source_etc(instrument_data)
    psf = np.ones((25, 25))
    etc.set_psf(psf, pixel_scale=10 * u.mas, full_flux=1250.0)

    result = etc.run(include_models=True)

    assert result.psf.data.sum() == pytest.approx(0.5)
    spaxels = result.models.targets[0].low.spatial
    # Each of the 12 spaxels covers 25 pixels of this flat PSF.
    np.testing.assert_allclose(spaxels, 25 / 1250, atol=1e-12)


@pytest.mark.parametrize(
    "full_flux", [True, "10", 0.0, -1.0, np.inf, np.nan, 8.0],
)
def test_set_psf_rejects_invalid_full_flux(instrument_data, full_flux):
    etc = cubesim.Etc(instrument_data)
    with pytest.raises((TypeError, ValueError), match="full_flux"):
        etc.set_psf(np.ones((3, 3)), pixel_scale=10 * u.mas, full_flux=full_flux)


@pytest.mark.parametrize("rotating", [False, True])
def test_extrapolated_halo_increases_target_signal(instrument_data, rotating):
    etc = _source_etc(instrument_data, rotating=rotating)
    y, x = np.indices((12, 12)) - 5.5
    width = 2.5
    index = 1.5
    stamp = (1 + (x**2 + y**2) / width**2) ** -index
    full_flux = np.pi * width**2 / (index - 1)
    etc.set_psf(stamp, pixel_scale=10 * u.mas, full_flux=full_flux)
    baseline = etc.run(include_models=True)

    etc.set_psf(
        stamp, pixel_scale=10 * u.mas, full_flux=full_flux, extrapolate_halo=True
    )
    extended = etc.run(include_models=True)

    np.testing.assert_array_equal(extended.psf.data, baseline.psf.data)
    np.testing.assert_array_equal(extended.signals.sky, baseline.signals.sky)
    assert extended.signals.target.sum() > baseline.signals.target.sum()
    assert extended.models.targets[0].low.spatial.sum() < 1.0
    assert extended.signals.target.value.max() == pytest.approx(
        baseline.signals.target.value.max(), rel=0.01
    )


def test_halo_recovers_withheld_wings_of_off_center_psf(instrument_data):
    y, x = np.indices((60, 60)) - 29.5
    width = 6.0
    index = 1.5
    image = (1 + ((x - 0.3) ** 2 + (y + 0.4) ** 2) / width**2) ** -index
    stamp = image[10:-10, 10:-10]
    full_flux = np.pi * width**2 / (index - 1)
    psf = load_psf(
        stamp,
        pixel_scale=10 * u.mas,
        instrument_root=instrument_data,
        full_flux=full_flux,
        extrapolate_halo=True,
    )
    assert psf.halo is not None
    np.testing.assert_array_equal(psf.halo.stamp, stamp / full_flux)
    inferred = psf.halo.render(image.shape)
    assert not inferred[10:-10, 10:-10].any()
    measured_flux = (image.sum() - stamp.sum()) / full_flux
    assert inferred.sum() == pytest.approx(measured_flux, rel=0.08)


@pytest.mark.parametrize("size", [12, 24])
def test_halo_sampling_respects_flux_budget_for_steep_wings(instrument_data, size):
    y, x = np.indices((size, size)) - (size - 1) / 2
    width = size / 5
    index = 2.5
    stamp = (1 + (x**2 + y**2) / width**2) ** -index
    full_flux = np.pi * width**2 / (index - 1)
    psf = load_psf(
        stamp,
        pixel_scale=10 * u.mas,
        instrument_root=instrument_data,
        full_flux=full_flux,
        extrapolate_halo=True,
    )
    assert psf.halo is not None
    far_halo_flux = psf.halo.render((512, 512)).sum()
    assert 0 < psf.halo.render((size + 4, size + 4)).sum() < far_halo_flux
    assert psf.data.sum() + far_halo_flux <= 1 + 1e-12


@pytest.mark.parametrize(
    ("full_flux", "extrapolate_halo", "error"),
    [
        (None, True, "requires full_flux"),
        (9.0, True, "below full_flux"),
        (10.0, True, "outer annuli"),
        (10.0, "yes", "must be a boolean"),
    ],
)
def test_set_psf_rejects_invalid_halo_requests(
    instrument_data, full_flux, extrapolate_halo, error
):
    etc = cubesim.Etc(instrument_data)
    with pytest.raises((TypeError, ValueError), match=error):
        etc.set_psf(
            np.ones((3, 3)),
            pixel_scale=10 * u.mas,
            full_flux=full_flux,
            extrapolate_halo=extrapolate_halo,
        )


@pytest.mark.parametrize("shape", [(31, 35), (32, 36)])
def test_set_psf_centers_smooth_asymmetric_odd_and_even_arrays(
    instrument_data,
    shape: tuple[int, int],
) -> None:
    y, x = np.indices(shape)
    source = np.exp(
        -0.5
        * (
            ((x - ((shape[1] - 1) / 2 + 0.7)) / 1.3) ** 2
            + ((y - ((shape[0] - 1) / 2 - 0.45)) / 1.7) ** 2
        )
    )
    etc = cubesim.Etc(instrument_data)

    etc.set_psf(source, pixel_scale=10 * u.mas)

    assert etc._psf is not None
    center_x, center_y = _pixel_center_centroid(etc._psf.data)
    assert center_x == pytest.approx(shape[1] / 2, abs=1e-5)
    assert center_y == pytest.approx(shape[0] / 2, abs=1e-5)
    assert etc._psf.data.sum() == pytest.approx(1.0)


def test_set_psf_loads_relative_npy(instrument_data) -> None:
    np.save(instrument_data / "psf.npy", np.ones((3, 3)))
    etc = cubesim.Etc(instrument_data)

    etc.set_psf("psf.npy", pixel_scale=0.01 * u.arcsec)

    assert etc._psf is not None
    assert etc._psf.path == (instrument_data / "psf.npy").resolve()
    assert np.isclose(etc._psf.pixel_scale.to_value(u.mas), 10.0)


def test_set_psf_loads_fits_pixel_scale(instrument_data) -> None:
    path = instrument_data / "psf.fits"
    fits.writeto(path, np.ones((3, 3)), header=fits.Header({"PIXSCALE": 4.0}))
    etc = cubesim.Etc(instrument_data)

    etc.set_psf(path)

    assert etc._psf is not None
    assert etc._psf.pixel_scale == 4 * u.mas


def test_set_psf_rejects_fits_without_pixel_scale(instrument_data) -> None:
    path = instrument_data / "psf.fits"
    fits.writeto(path, np.ones((3, 3)))
    etc = cubesim.Etc(instrument_data)

    with pytest.raises(ValueError, match="missing PIXSCALE"):
        etc.set_psf(path)


def test_set_psf_rejects_pickle_backed_npy(instrument_data) -> None:
    path = instrument_data / "psf.npy"
    np.save(path, np.array([[object()]], dtype=object), allow_pickle=True)
    etc = cubesim.Etc(instrument_data)

    with pytest.raises(ValueError, match="allow_pickle=False"):
        etc.set_psf(path, pixel_scale=1 * u.mas)


@pytest.mark.parametrize(
    ("array", "error"),
    [
        (np.ones(3), "2D"),
        (np.empty((0, 0)), "non-empty"),
        (np.array([[True]]), "real numeric"),
        (np.array([[1 + 1j]]), "real numeric"),
        (np.array([["1"]]), "real numeric"),
        (np.array([[np.nan]]), "finite"),
        (np.array([[-1.0, 2.0]]), "non-negative"),
        (np.zeros((2, 2)), "strictly positive"),
    ],
)
def test_set_psf_rejects_invalid_arrays(instrument_data, array, error) -> None:
    etc = cubesim.Etc(instrument_data)

    with pytest.raises((TypeError, ValueError), match=error):
        etc.set_psf(array, pixel_scale=1 * u.mas)


@pytest.mark.parametrize(
    "pixel_scale",
    [1.0, True * u.mas, (1 + 1j) * u.mas, 0 * u.mas, np.inf * u.mas, 1 * u.s],
)
def test_set_psf_rejects_invalid_pixel_scale(instrument_data, pixel_scale) -> None:
    etc = cubesim.Etc(instrument_data)

    with pytest.raises((TypeError, ValueError, u.UnitConversionError)):
        etc.set_psf(np.ones((2, 2)), pixel_scale=pixel_scale)


def test_set_psf_rejects_pickle_file(instrument_data) -> None:
    path = instrument_data / "psf.pkl"
    path.write_bytes(b"not loaded")
    etc = cubesim.Etc(instrument_data)

    with pytest.raises(ValueError, match="FITS or NPY"):
        etc.set_psf(path, pixel_scale=1 * u.mas)


def _pixel_center_centroid(array: np.ndarray) -> tuple[float, float]:
    y, x = np.indices(array.shape)
    total = array.sum()
    return (
        float(((x + 0.5) * array).sum() / total),
        float(((y + 0.5) * array).sum() / total),
    )


def _source_etc(instrument_data, *, rotating=False) -> cubesim.Etc:
    etc = cubesim.Etc(instrument_data)
    etc.configure(scale="50mas", disperser="r3000.yj", atmosphere="airmass10_pwv10")
    spatial = cubesim.Point()
    velocity = None
    if rotating:
        spatial = cubesim.Gaussian(fwhm=30 * u.mas)
        velocity = cubesim.RotatingDisk(
            maximum_velocity=200 * u.km / u.s,
            turnover_radius=50 * u.mas,
            inclination=45 * u.deg,
            position_angle=45 * u.deg,
        )
    etc.add_target(
        ifu_offset=(0 * u.mas, 0 * u.mas),
        spatial=spatial,
        spectrum=cubesim.GaussianLines(
            wavelength=1.1 * u.um,
            flux=1e-17 * u.erg / (u.s * u.cm**2),
            dispersion=40 * u.km / u.s,
        ),
        velocity=velocity,
    )
    etc.set_exposure(time=100 * u.s, n_target=2)
    return etc
