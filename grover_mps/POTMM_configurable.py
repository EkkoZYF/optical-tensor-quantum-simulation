"""User-facing configurable wrapper around POTMM_8_flexible.

Wavelengths are supplied in nanometres and the active wavelength count is
determined by the first dimension of the input tensor.  Linear phase factors
are supplied explicitly for every tensor input row.
"""

import math

import numpy as np
import torch

from POTMM_8_flexible import Bigfunc


class ConfigurablePOTMM:
    """Flexible wavelength and linear-phase interface for POTMM."""

    def __init__(
        self,
        configured_wavelengths_nm,
        *,
        z=350e-3,
        pixel_size=3.6e-6,
        grid_size=2500,
        aperture_rate=6,
        detector_margin_pixels=400,
        wavelength_bin_width_nm=6.0,
        device=None,
        clear_cache_between_wavelengths=False,
    ):
        wavelengths_nm = tuple(
            float(value)
            for value in configured_wavelengths_nm
        )
        if not wavelengths_nm:
            raise ValueError(
                "configured_wavelengths_nm must not be empty."
            )
        if any(
            not math.isfinite(value) or value <= 0
            for value in wavelengths_nm
        ):
            raise ValueError(
                "Every configured wavelength must be positive and finite."
            )
        if len(set(wavelengths_nm)) != len(wavelengths_nm):
            raise ValueError(
                "configured_wavelengths_nm must not contain duplicates."
            )

        self.configured_wavelengths_nm = wavelengths_nm
        self.configured_wavelengths_m = tuple(
            value * 1e-9
            for value in wavelengths_nm
        )
        self.z = float(z)
        self.pixel_size = float(pixel_size)
        self.grid_size = int(grid_size)
        self.aperture_rate = int(aperture_rate)
        self.grid_size_full = self.grid_size * self.aperture_rate
        self.detector_margin_pixels = int(detector_margin_pixels)
        self.wavelength_bin_width_m = (
            float(wavelength_bin_width_nm) * 1e-9
        )

        if not 0 <= self.detector_margin_pixels < self.grid_size_full / 2:
            raise ValueError(
                "detector_margin_pixels must lie between zero and half "
                "the full grid size."
            )
        if self.wavelength_bin_width_m <= 0:
            raise ValueError(
                "wavelength_bin_width_nm must be positive."
            )

        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self.device = torch.device(device)

        self._potmm, self.rayleigh_sommerfeld = Bigfunc(
            wavelengths=self.configured_wavelengths_m,
            z=self.z,
            pixel_size=self.pixel_size,
            grid_size=self.grid_size,
            aperture_rate=self.aperture_rate,
            device_override=self.device,
            clear_cache_between_wavelengths=(
                clear_cache_between_wavelengths
            ),
        )

    def _wavelength_indices(self, active_wavelengths_nm):
        active = tuple(float(value) for value in active_wavelengths_nm)
        indices = []

        for wavelength in active:
            differences = np.abs(
                np.asarray(self.configured_wavelengths_nm) - wavelength
            )
            index = int(np.argmin(differences))
            if differences[index] > 1e-6:
                raise ValueError(
                    f"Active wavelength {wavelength} nm is not present in "
                    f"the configured list "
                    f"{self.configured_wavelengths_nm}."
                )
            indices.append(index)

        if len(set(indices)) != len(indices):
            raise ValueError(
                "active_wavelengths_nm must not contain duplicates."
            )
        return active, tuple(indices)

    def maximum_safe_phase_factor(self, active_wavelengths_nm):
        """Return the Nyquist-and-detector limited absolute phase factor."""

        active = np.asarray(
            active_wavelengths_nm,
            dtype=np.float64,
        ) * 1e-9
        if active.size == 0:
            raise ValueError("At least one active wavelength is required.")

        available_pixels = (
            self.grid_size_full / 2
            - self.detector_margin_pixels
        )
        detector_limit = (
            available_pixels
            * self.pixel_size**2
            / (active.max() * self.z)
        )
        # Remain strictly below the sampled spatial-frequency Nyquist limit.
        return float(min(0.5 - 1e-6, detector_limit))

    def predicted_peak_columns(
        self,
        active_wavelengths_nm,
        linear_phase_factors,
    ):
        """Predict detector columns for every phase-by-wavelength peak."""

        wavelengths_m = np.asarray(
            active_wavelengths_nm,
            dtype=np.float64,
        ) * 1e-9
        factors = np.asarray(
            linear_phase_factors,
            dtype=np.float64,
        )
        center = self.grid_size_full / 2
        return (
            center
            + factors[:, None]
            * wavelengths_m[None, :]
            * self.z
            / self.pixel_size**2
        )

    def _validate_layout(
        self,
        active_wavelengths_nm,
        linear_phase_factors,
    ):
        factors = tuple(float(value) for value in linear_phase_factors)
        if any(not math.isfinite(value) for value in factors):
            raise ValueError("Every linear phase factor must be finite.")

        safe_limit = self.maximum_safe_phase_factor(
            active_wavelengths_nm
        )
        if any(abs(value) > safe_limit for value in factors):
            raise ValueError(
                f"The requested phase factors {factors} exceed the safe "
                f"absolute limit {safe_limit:.6f} for the selected "
                "wavelengths and detector margin."
            )

        columns = self.predicted_peak_columns(
            active_wavelengths_nm,
            factors,
        )
        lower = self.detector_margin_pixels
        upper = self.grid_size_full - self.detector_margin_pixels
        if np.any(columns < lower) or np.any(columns > upper):
            raise ValueError(
                "At least one predicted wavelength/phase peak lies outside "
                "the detector safety margin."
            )
        return factors, columns, safe_limit

    def __call__(
        self,
        tensor,
        matrix,
        *,
        active_wavelengths_nm=None,
        linear_phase_factors=None,
        return_metadata=False,
    ):
        """Run POTMM with explicitly selected wavelengths and phases.

        Parameters
        ----------
        tensor : torch.Tensor
            Shape ``[num_active_wavelengths, num_phases, contraction]``.
        matrix : torch.Tensor
            Shape ``[contraction, output]``.
        active_wavelengths_nm : sequence of float
            One wavelength value for every tensor wavelength channel.
        linear_phase_factors : sequence of float
            One dimensionless factor for every tensor input row.
        """

        if tensor.ndim != 3:
            raise ValueError(
                "tensor must have shape [wavelength, phase, contraction]."
            )

        wavelength_count, phase_count, _ = tensor.shape
        if active_wavelengths_nm is None:
            active_wavelengths_nm = (
                self.configured_wavelengths_nm[:wavelength_count]
            )
        if linear_phase_factors is None:
            raise ValueError(
                "linear_phase_factors must be supplied explicitly."
            )

        active, indices = self._wavelength_indices(
            active_wavelengths_nm
        )
        if len(active) != wavelength_count:
            raise ValueError(
                f"tensor has {wavelength_count} wavelength channels, but "
                f"{len(active)} active wavelengths were supplied."
            )
        if len(linear_phase_factors) != phase_count:
            raise ValueError(
                f"tensor has {phase_count} phase rows, but "
                f"{len(linear_phase_factors)} phase factors were supplied."
            )

        factors, columns, safe_limit = self._validate_layout(
            active,
            linear_phase_factors,
        )

        field, metadata = self._potmm(
            tensor,
            matrix,
            wavelength_indices=indices,
            linear_phase_factors=factors,
            return_metadata=True,
        )
        metadata["active_wavelengths_nm"] = active
        metadata["wavelength_bin_width"] = (
            self.wavelength_bin_width_m
        )
        metadata["predicted_peak_columns"] = tuple(
            tuple(float(value) for value in row)
            for row in columns
        )
        metadata["maximum_safe_phase_factor"] = safe_limit
        metadata["detector_margin_pixels"] = (
            self.detector_margin_pixels
        )

        if return_metadata:
            return field, metadata
        return field


def build_configurable_potmm(
    configured_wavelengths_nm,
    **kwargs,
):
    return ConfigurablePOTMM(
        configured_wavelengths_nm,
        **kwargs,
    )
