"""Backend equivalence checks through the public ETC entry point."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from ao_core.dispatch import Backend, EquivalenceContext, Precision, fastest_backend

import cubesim
from cubesim import _calculation


@pytest.fixture
def etc(instrument_data) -> cubesim.Etc:
    etc = cubesim.Etc(instrument_data)
    etc.configure(scale="50mas", disperser="r3000.yj", atmosphere="airmass10_pwv10")
    etc.set_exposure(time=60 * u.s, n_target=2)
    return etc


@pytest.mark.parametrize(
    ("pixel_scale", "offset"), [(10, (0, 0)), (8.812, (12.5, 69.0))]
)
def test_point_etc_resampling_backends_are_equivalent(etc, pixel_scale, offset) -> None:
    wave = 1.1 * u.micron
    etc.add_target(
        ifu_offset=tuple(value * u.mas for value in offset),
        spatial=cubesim.Point(),
        spectrum=cubesim.GaussianLines(
            wavelength=wave,
            flux=1e-17 * u.erg / (u.s * u.cm**2),
            dispersion=40 * u.km / u.s,
        ),
    )
    y, x = np.indices((13, 15))
    psf = np.exp(-((x - 7) ** 2 + (y - 6) ** 2) / 5)
    psf += 0.15 * np.exp(-((x - 9) ** 2 + (y - 5) ** 2) / 8)
    etc.set_psf(psf, pixel_scale=pixel_scale * u.mas)
    etc.add_aperture(name="line", size=(3, 4, 4))

    with EquivalenceContext(
        reference=(Backend.SIMPLE, Precision.F64),
        alternates=[(Backend.CPU, Precision.F64)],
    ) as context:
        for backend, _ in context.runs():
            result = etc.run(backend=backend)
            assert result.apertures[0].snr > 0

        context.check(expected_passes=("resample_spatial",))


def _configure_rotating_sersic(etc, wavelength, continuum, extrapolate_halo) -> None:
    angle = 45 * u.deg
    etc.add_target(
        ifu_offset=(12.5 * u.mas, -8.5 * u.mas),
        spatial=cubesim.Sersic(
            effective_radius=70 * u.mas,
            index=1,
            axis_ratio=0.6,
            position_angle=angle,
        ),
        spectrum=cubesim.GaussianLines(
            wavelength=wavelength * u.micron,
            flux=1e-17 * u.erg / (u.s * u.cm**2),
            dispersion=40 * u.km / u.s,
            continuum=continuum,
        ),
        velocity=cubesim.RotatingDisk(
            maximum_velocity=220 * u.km / u.s,
            turnover_radius=55 * u.mas,
            inclination=53 * u.deg,
            position_angle=angle,
        ),
    )
    y, x = np.indices((10, 12))
    width = 2.5
    index = 1.5
    psf = (1 + ((x - 5.3) ** 2 + (y - 4.7) ** 2) / width**2) ** -index
    full_flux = np.pi * width**2 / (index - 1) if extrapolate_halo else None
    etc.set_psf(
        psf,
        pixel_scale=20 * u.mas,
        full_flux=full_flux,
        extrapolate_halo=extrapolate_halo,
    )
    etc.add_aperture(name="blue", size=(3, 4, 4), start=(0, 0, 0))


@pytest.mark.parametrize("extrapolate_halo", [False, True], ids=["stamp", "halo"])
@pytest.mark.parametrize(
    ("wavelength", "continuum"),
    [(0.9501, None), (1.1, 1e-17 * u.erg / (u.s * u.cm**2 * u.micron))],
    ids=["band-edge-line", "line-with-continuum"],
)
def test_rotating_sersic_etc_backends_are_equivalent(
    etc, wavelength, continuum, extrapolate_halo
) -> None:
    _configure_rotating_sersic(etc, wavelength, continuum, extrapolate_halo)
    cpu = (Backend.CPU, Precision.F64)
    mps = (Backend.MPS, Precision.F32)
    alternates = [cpu]
    expected_fallbacks = None

    if fastest_backend((Backend.MPS, Backend.CPU)) is Backend.MPS:
        alternates.append(mps)
        expected_fallbacks = {
            ("resample_spatial", mps): cpu,
            ("detector_overlap_weights", mps): cpu,
        }

    with EquivalenceContext(
        reference=(Backend.SIMPLE, Precision.F64),
        alternates=alternates,
    ) as context:
        for backend, _ in context.runs():
            result = etc.run(backend=backend)
            assert result.apertures[0].snr > 0

        context.check(
            expected_passes=(
                "resample_spatial",
                "detector_overlap_weights",
                "varying_velocity_cube",
            ),
            expected_fallbacks=expected_fallbacks,
        )


def test_uniform_velocity_cube_bypasses_spatial_fft(etc, monkeypatch) -> None:
    etc.add_target(
        ifu_offset=(0 * u.mas, 0 * u.mas),
        spatial=cubesim.Uniform(),
        spectrum=cubesim.GaussianLines(
            wavelength=1.1 * u.micron,
            flux=1e-17 * u.erg / (u.s * u.cm**2 * u.arcsec**2),
            dispersion=40 * u.km / u.s,
        ),
        velocity=cubesim.RotatingDisk(
            maximum_velocity=220 * u.km / u.s,
            turnover_radius=55 * u.mas,
            inclination=53 * u.deg,
            position_angle=45 * u.deg,
        ),
    )

    def unexpected_fft(*args):
        pytest.fail("A uniform source should bypass the spatial FFT")

    monkeypatch.setattr(_calculation, "_spatial_fft_convolver_mps", unexpected_fft)
    alternates = [(Backend.CPU, Precision.F64)]
    if fastest_backend((Backend.MPS, Backend.CPU)) is Backend.MPS:
        alternates.append((Backend.MPS, Precision.F32))

    with EquivalenceContext(
        reference=(Backend.SIMPLE, Precision.F64), alternates=alternates
    ) as context:
        for backend, _ in context.runs():
            result = etc.run(backend=backend)
            assert result.signals.target.value.sum() > 0

        context.check(expected_passes=("varying_velocity_cube",))


@pytest.mark.parametrize("extrapolate_halo", [False, True], ids=["stamp", "halo"])
def test_rotating_sersic_cpu_reuses_psf_fft_across_chunks(
    etc, extrapolate_halo, monkeypatch
) -> None:
    _configure_rotating_sersic(
        etc,
        wavelength=0.9501,
        continuum=None,
        extrapolate_halo=extrapolate_halo,
    )
    psf_transforms = []
    forward_shapes = []
    inverse_shapes = []
    rfftn = _calculation.rfftn
    rfft = _calculation.rfft
    irfft = _calculation.irfft

    def record_psf_transform(values, *, s, axes):
        psf_transforms.append((values.shape, s))
        return rfftn(values, s=s, axes=axes)

    def record_forward_transform(values, *, n, axis):
        forward_shapes.append(values.shape)
        return rfft(values, n=n, axis=axis)

    def record_inverse_transform(values, *, n, axis):
        inverse_shapes.append(values.shape)
        return irfft(values, n=n, axis=axis)

    monkeypatch.setattr(_calculation, "_VELOCITY_CHUNK_ELEMENTS", 6_000)
    monkeypatch.setattr(_calculation, "rfftn", record_psf_transform)
    monkeypatch.setattr(_calculation, "rfft", record_forward_transform)
    monkeypatch.setattr(_calculation, "irfft", record_inverse_transform)

    etc.run(backend=Backend.CPU)

    ((kernel_shape, fft_shape),) = psf_transforms
    assert len(forward_shapes) == len(inverse_shapes) > 1
    assert all(
        padded < source + kernel - 1
        for padded, source, kernel in zip(
            fft_shape, forward_shapes[0][:2], kernel_shape, strict=True
        )
    )
    assert all(
        forward[0] == inverse[0] < fft_shape[0]
        for forward, inverse in zip(forward_shapes, inverse_shapes, strict=True)
    )
