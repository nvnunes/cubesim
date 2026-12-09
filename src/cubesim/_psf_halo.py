"""Flux-constrained extrapolation of a sampled PSF's outer wings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import ndimage
from scipy.optimize import least_squares

_TRANSITION_PIXELS = 3.0
_ANGLES = np.linspace(0.0, 2 * np.pi, 512, endpoint=False)
_RADIAL_NODES, _RADIAL_WEIGHTS = leggauss(8)


@dataclass(frozen=True, slots=True)
class PsfHalo:
    """Moffat wings and a boundary profile in PSF pixel coordinates."""

    stamp: np.ndarray
    center_shift: tuple[float, float]
    boundary: np.ndarray
    transition_pixels: float
    width: float
    index: float
    amplitude: float
    missing_flux: float

    def render(self, shape: tuple[int, int]) -> np.ndarray:
        """Sample the halo outside the stamp on a concentric pixel grid."""
        half_shape = (self.stamp.shape[0] / 2, self.stamp.shape[1] / 2)
        y = np.arange(shape[0]) + 0.5 - shape[0] / 2
        x = np.arange(shape[1]) + 0.5 - shape[1] / 2
        exterior = (abs(y[:, None]) > half_shape[0]) | (
            abs(x[None, :]) > half_shape[1]
        )
        rows, columns = np.nonzero(exterior)
        offset_y = y[rows] + self.center_shift[0]
        offset_x = x[columns] + self.center_shift[1]
        radius = np.hypot(offset_y, offset_x)
        angle = np.arctan2(offset_y, offset_x)
        edge = _boundary_radius(half_shape, self.center_shift, angle)
        boundary = np.interp(angle, _ANGLES, self.boundary, period=2 * np.pi)
        weight = _transition_weight((radius - edge) / self.transition_pixels)
        image = np.zeros(shape)
        image[rows, columns] = (1 - weight) * boundary + (
            weight * self.amplitude * _moffat(radius, self.width, self.index)
        )
        # Pixel-center sampling can slightly exceed the continuous integral.
        sampled_flux = image.sum()
        if sampled_flux > self.missing_flux:
            image *= self.missing_flux / sampled_flux
        return image


def fit_psf_halo(data: np.ndarray, center_shift: tuple[float, float]) -> PsfHalo:
    """Fit a halo whose integral outside the stamp closes the flux budget."""
    half_y, half_x = (size / 2 for size in data.shape)
    half_shape = (half_y, half_x)
    shift_y, shift_x = center_shift
    y = np.arange(data.shape[0]) + 0.5 - half_y + shift_y
    x = np.arange(data.shape[1]) + 0.5 - half_x + shift_x
    radius = np.hypot(y[:, None], x[None, :])
    half_width = min(half_shape)
    inner_radius = 0.6 * half_width
    outer = radius >= inner_radius
    bin_width = max(1.0, half_width / 15)
    bins = ((radius[outer] - inner_radius) / bin_width).astype(int)
    counts = np.bincount(bins)
    flux = np.bincount(bins, weights=data[outer])
    radii = np.bincount(bins, weights=radius[outer])
    usable = (counts >= 8) & (flux > 0)
    if np.count_nonzero(usable) < 3:
        raise ValueError("PSF halo extrapolation requires three populated outer annuli.")
    annular_radius = radii[usable] / counts[usable]
    log_brightness = np.log(flux[usable] / counts[usable])

    edge = _boundary_radius(half_shape, center_shift, _ANGLES)
    sample_radius = edge - 0.5
    boundary = ndimage.map_coordinates(
        ndimage.gaussian_filter(data, sigma=0.5),
        [
            sample_radius * np.sin(_ANGLES) + half_y - shift_y - 0.5,
            sample_radius * np.cos(_ANGLES) + half_x - shift_x - 0.5,
        ],
        order=1,
        mode="nearest",
    )
    missing_flux = 1.0 - data.sum()
    angle_step = 2 * np.pi / len(_ANGLES)
    transition_pixels = _TRANSITION_PIXELS
    # The integral of the boundary contribution is linear plus quadratic in
    # transition width. Shorten the seam if needed to leave flux for the tail.
    edge_flux = angle_step * np.sum(boundary * edge) / 2
    curvature_flux = 0.15 * angle_step * boundary.sum()
    boundary_flux = transition_pixels * (
        edge_flux + transition_pixels * curvature_flux
    )
    if boundary_flux > missing_flux / 2:
        transition_pixels *= (missing_flux / 2) / boundary_flux
        boundary_flux = transition_pixels * (
            edge_flux + transition_pixels * curvature_flux
        )
    tail_flux = missing_flux - boundary_flux
    unit_radius = (_RADIAL_NODES + 1) / 2
    transition_radius = edge[:, None] + transition_pixels * unit_radius
    transition_area = transition_radius * _RADIAL_WEIGHTS * (transition_pixels / 2)
    weight = _transition_weight(unit_radius)

    def amplitude(width: float, index: float) -> float:
        transition = np.sum(
            weight * _moffat(transition_radius, width, index) * transition_area
        )
        tail = width**2 / (2 * (index - 1)) * np.sum(
            _moffat(edge + transition_pixels, width, index - 1)
        )
        return tail_flux / (angle_step * (transition + tail))

    def residual(parameters: np.ndarray) -> np.ndarray:
        width, index_offset = np.exp(parameters)
        index = 1 + index_offset
        brightness = amplitude(width, index) * _moffat(annular_radius, width, index)
        return np.log(brightness) - log_brightness

    fit = least_squares(
        residual,
        np.log([half_width / 3, 0.5]),
        bounds=(np.log([0.5, 0.01]), np.log([4 * max(half_shape), 20.0])),
        loss="soft_l1",
        f_scale=0.2,
    )
    if not fit.success:
        raise ValueError("PSF halo fit did not converge.")
    width, index_offset = np.exp(fit.x)
    index = 1 + index_offset
    data.setflags(write=False)
    boundary.setflags(write=False)
    return PsfHalo(
        stamp=data,
        center_shift=center_shift,
        boundary=boundary,
        transition_pixels=transition_pixels,
        width=width,
        index=index,
        amplitude=amplitude(width, index),
        missing_flux=missing_flux,
    )


def _boundary_radius(
    half_shape: tuple[float, float],
    center_shift: tuple[float, float],
    angle: np.ndarray,
) -> np.ndarray:
    half_y, half_x = half_shape
    shift_y, shift_x = center_shift
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    edge_y = half_y + np.sign(sin_angle) * shift_y
    edge_x = half_x + np.sign(cos_angle) * shift_x
    return 1 / np.maximum(abs(sin_angle) / edge_y, abs(cos_angle) / edge_x)


def _transition_weight(distance: np.ndarray) -> np.ndarray:
    fraction = np.clip(distance, 0, 1)
    return fraction**2 * (3 - 2 * fraction)


def _moffat(radius: np.ndarray, width: float, index: float) -> np.ndarray:
    return (1 + (radius / width)**2) ** -index
