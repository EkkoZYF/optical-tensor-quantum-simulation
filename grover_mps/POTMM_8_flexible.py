"""
Memory-optimized eight-wavelength photonic optical tensor-matrix multiplier.

The implementation streams one wavelength at a time.  It never stores an
eight-wavelength 12000 x 12000 input field or transfer function.  For each
wavelength, one transfer function H_w is generated, reused for all eight
propagation stages, and released after its output intensity has been added to
the two-dimensional accumulator.

Typical use
-----------

    POTMM, rayleigh_sommerfeld = Bigfunc()
    output_amplitude = POTMM(input_tensor, input_matrix)

Input shapes
------------

    input_tensor: [wavelength, input_row, contraction_index]
    input_matrix: [contraction_index, output_column]
"""

import math
import os

if os.name != "nt":
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_WAVELENGTHS = (
    0.510e-6,
    0.516e-6,
    0.522e-6,
    0.528e-6,
    0.534e-6,
    0.540e-6,
    0.546e-6,
    0.552e-6,
)


class StreamingPOTMM8W:
    """Single-wavelength streaming implementation of POTMM_8."""

    def __init__(
        self,
        wavelengths=DEFAULT_WAVELENGTHS,
        z=300e-3,
        pixel_size=3.6e-6,
        grid_size=3000,
        aperture_rate=4,
        device_override=None,
        clear_cache_between_wavelengths=False,
    ):
        self.device = (
            torch.device(device_override)
            if device_override is not None
            else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.z = float(z)
        self.pixel_size = float(pixel_size)
        self.grid_size = int(grid_size)
        self.aperture_rate = int(aperture_rate)
        self.grid_size_full = (
            self.grid_size * self.aperture_rate
        )
        self.window_size = (
            self.grid_size * self.pixel_size
        )
        self.window_size_full = (
            self.window_size * self.aperture_rate
        )
        self.clear_cache_between_wavelengths = bool(
            clear_cache_between_wavelengths
        )

        self.wavelengths = torch.tensor(
            wavelengths,
            dtype=torch.float32,
            device=self.device,
        )
        self.wave_numbers = (
            2 * torch.pi / self.wavelengths
        )

        # Small one-dimensional coordinates are retained.  The common
        # two-dimensional frequency-squared grid is about 0.54 GiB for a
        # 12000 x 12000 field, far smaller than an 8-wavelength complex H.
        fx = torch.fft.fftfreq(
            self.grid_size_full,
            d=self.pixel_size,
            device=self.device,
        )
        fx_squared = fx.square()
        self.frequency_squared = (
            fx_squared[:, None]
            + fx_squared[None, :]
        )
        del fx, fx_squared

        x_full = torch.linspace(
            -self.window_size_full / 2,
            self.window_size_full / 2,
            self.grid_size_full,
            dtype=torch.float32,
            device=self.device,
        )
        self.x_full_squared = x_full.square()
        del x_full

    @staticmethod
    def _symmetric_padding(target_size, current_size):
        """Return before/after padding that exactly reaches target_size."""

        total = int(target_size - current_size)
        if total < 0:
            raise ValueError(
                f"Cannot pad size {current_size} to {target_size}."
            )
        before = total // 2
        after = total - before
        return before, after

    def _build_transfer_function(self, wavelength_index):
        """Generate one 12000 x 12000 complex transfer function H_w."""

        wavelength = self.wavelengths[wavelength_index]
        wave_number = self.wave_numbers[wavelength_index]

        # Reuse one float32 temporary through all real-valued operations.
        phase = self.frequency_squared * (
            -wavelength.square()
        )
        phase.add_(1.0)
        phase.clamp_min_(0.0)
        phase.sqrt_()
        phase.mul_(wave_number * self.z / 2)

        transfer_function = torch.exp(1j * phase)
        del phase
        return transfer_function

    @staticmethod
    def rayleigh_sommerfeld_tensor(field, transfer_function):
        """Propagate one two-dimensional complex field."""

        field = torch.fft.ifftshift(
            field,
            dim=(-2, -1),
        )
        field = torch.fft.fft2(
            field,
            dim=(-2, -1),
        )
        field.mul_(transfer_function)
        field = torch.fft.ifft2(
            field,
            dim=(-2, -1),
        )
        field = torch.fft.fftshift(
            field,
            dim=(-2, -1),
        )
        return field

    def _legacy_linear_phase_factors(self, in1):
        """Return the dimensionless phase factors used by older demos.

        A factor ``q`` represents the spatial frequency ``q / pixel_size``.
        Keeping this calculation separate preserves all existing POTMM_8
        calls while allowing new callers to provide an explicit layout.
        """

        factors = []
        for row_index in range(in1):
            if row_index < 8 / 2 + 1:
                factor = (
                    row_index * 0.75 / ((10 / 3) * in1)
                    + 2 / (2 * 5)
                )
            else:
                factor = (
                    (row_index - (in1 / 2 + 1))
                    * 0.35
                    / ((10 / 3) * (in1 - (in1 / 2 + 1)))
                    + (in1 / 2 + 1.1)
                    * 0.75
                    / ((10 / 3) * in1)
                    + 2 / (2 * 5)
                )
            factors.append(float(factor))
        return tuple(factors)

    def _build_linear_phase(
        self,
        in1,
        linear_phase_factors=None,
    ):
        """Construct row phases from optional dimensionless frequencies.

        ``linear_phase_factors[j]`` is ``pixel_size * spatial_frequency``
        for input row ``j``.  Explicit factors must remain inside the sampled
        spatial-frequency Nyquist interval ``(-0.5, 0.5)``.
        """

        sep1 = 10
        x = torch.linspace(
            -self.window_size / 2,
            self.window_size / 2,
            self.grid_size,
            dtype=torch.float32,
            device=self.device,
        )
        linear_phase = torch.zeros(
            (in1 * sep1, self.grid_size),
            dtype=torch.complex64,
            device=self.device,
        )

        if linear_phase_factors is None:
            phase_factors = self._legacy_linear_phase_factors(in1)
        else:
            if len(linear_phase_factors) != in1:
                raise ValueError(
                    "linear_phase_factors must contain one value for "
                    "each tensor input row."
                )
            phase_factors = tuple(
                float(value)
                for value in linear_phase_factors
            )
            if not all(math.isfinite(value) for value in phase_factors):
                raise ValueError(
                    "linear_phase_factors must all be finite."
                )
            if any(abs(value) >= 0.5 for value in phase_factors):
                raise ValueError(
                    "Every explicit linear phase factor must satisfy "
                    "abs(value) < 0.5 to avoid spatial aliasing."
                )

        for row_index, phase_factor in enumerate(phase_factors):
            spatial_frequency = phase_factor / self.pixel_size

            linear_phase[sep1 * row_index] = torch.exp(
                1j
                * 2
                * torch.pi
                * spatial_frequency
                * x
            )

        del x
        return linear_phase, phase_factors

    def _resolve_wavelength_indices(
        self,
        wavelength_count,
        wavelength_indices,
    ):
        """Validate the configured wavelength channels selected by a call."""

        if wavelength_indices is None:
            indices = tuple(range(wavelength_count))
        else:
            indices = tuple(int(index) for index in wavelength_indices)

        if len(indices) != wavelength_count:
            raise ValueError(
                "wavelength_indices must contain one configured wavelength "
                "index for each tensor wavelength channel."
            )
        if len(set(indices)) != len(indices):
            raise ValueError("wavelength_indices must not contain duplicates.")
        if any(
            index < 0 or index >= len(self.wavelengths)
            for index in indices
        ):
            raise ValueError(
                "wavelength_indices contains an index outside the "
                "configured wavelength list."
            )
        return indices

    def _build_weight(self, matrix, rep):
        """Encode and pad the common tensor-multiplication weight mask."""

        in2, out = matrix.shape
        sep = int(self.grid_size / out)

        matrix = matrix.to(
            device=self.device,
            dtype=torch.float32,
        )
        expanded = torch.repeat_interleave(
            matrix.transpose(0, 1),
            rep,
            dim=1,
        )

        weight_small = torch.zeros(
            (out * sep, in2 * rep),
            dtype=torch.complex64,
            device=self.device,
        )
        for output_index in range(out):
            weight_small[sep * output_index] = expanded[
                output_index
            ]
        del expanded

        left, right = self._symmetric_padding(
            self.grid_size_full,
            weight_small.shape[1],
        )
        top, bottom = self._symmetric_padding(
            self.grid_size_full,
            weight_small.shape[0],
        )
        weight = F.pad(
            weight_small,
            (left, right, top, bottom),
        )
        del weight_small
        return weight

    def _build_single_wavelength_input(
        self,
        tensor_slice,
        rep,
        linear_phase,
    ):
        """Encode and pad only one wavelength channel."""

        in1, in2 = tensor_slice.shape
        sep1 = 10

        tensor_slice = tensor_slice.to(
            device=self.device,
            dtype=torch.float32,
        )
        expanded = torch.repeat_interleave(
            tensor_slice,
            rep,
            dim=1,
        )

        field_small = torch.zeros(
            (in1 * sep1, in2 * rep),
            dtype=torch.complex64,
            device=self.device,
        )
        for row_index in range(in1):
            field_small[sep1 * row_index] = expanded[
                row_index
            ]
        del expanded

        field_small.mul_(linear_phase)
        field_small = torch.flip(
            field_small,
            dims=[1],
        )

        left, right = self._symmetric_padding(
            self.grid_size_full,
            field_small.shape[1],
        )
        top, bottom = self._symmetric_padding(
            self.grid_size_full,
            field_small.shape[0],
        )
        field = F.pad(
            field_small,
            (left, right, top, bottom),
        )
        del field_small
        return field

    def POTMM(
        self,
        tensor,
        matrix,
        pad_weight=None,
        *,
        wavelength_indices=None,
        linear_phase_factors=None,
        return_metadata=False,
    ):
        """
        Run POTMM with wavelength streaming and return real amplitude.

        ``pad_weight`` is accepted only for compatibility with older callers;
        padding is now calculated internally and the argument is ignored.
        """

        del pad_weight

        if tensor.ndim != 3:
            raise ValueError(
                "tensor must have shape "
                "[wavelength, input_row, contraction_index]."
            )
        if matrix.ndim != 2:
            raise ValueError(
                "matrix must have shape "
                "[contraction_index, output_column]."
            )

        wavelength_count, in1, in2 = tensor.shape
        if matrix.shape[0] != in2:
            raise ValueError(
                "tensor.shape[2] must equal matrix.shape[0]."
            )
        if wavelength_count > len(self.wavelengths):
            raise ValueError(
                f"Received {wavelength_count} wavelength channels, "
                f"but only {len(self.wavelengths)} are configured."
            )
        if self.grid_size % in2 != 0:
            raise ValueError(
                "The current implementation requires grid_size to be "
                "divisible by the contraction dimension."
            )

        selected_wavelength_indices = self._resolve_wavelength_indices(
            wavelength_count,
            wavelength_indices,
        )

        rep = self.grid_size // in2
        linear_phase, phase_factors = self._build_linear_phase(
            in1,
            linear_phase_factors=linear_phase_factors,
        )
        weight = self._build_weight(matrix, rep)

        intensity_sum = torch.zeros(
            (
                self.grid_size_full,
                self.grid_size_full,
            ),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode():
            for tensor_wavelength_index, wavelength_index in enumerate(
                selected_wavelength_indices
            ):
                transfer_function = (
                    self._build_transfer_function(
                        wavelength_index
                    )
                )
                wave_number = self.wave_numbers[
                    wavelength_index
                ]

                lens_half = torch.exp(
                    -1j
                    * wave_number
                    * self.x_full_squared
                    / self.z
                )
                lens_full = torch.exp(
                    -1j
                    * wave_number
                    * self.x_full_squared
                    / (2 * self.z)
                )

                field = self._build_single_wavelength_input(
                    tensor[tensor_wavelength_index],
                    rep,
                    linear_phase,
                )

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_half[None, :])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_full[:, None])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_half[None, :])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(weight)

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_half[:, None])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_full[None, :])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field.mul_(lens_half[:, None])

                field = self.rayleigh_sommerfeld_tensor(
                    field,
                    transfer_function,
                )
                field = torch.flip(field, dims=[0])

                intensity_sum.add_(
                    field.abs().square()
                )

                del (
                    field,
                    transfer_function,
                    lens_half,
                    lens_full,
                )

                if (
                    self.clear_cache_between_wavelengths
                    and self.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()

        del linear_phase, weight

        maximum = intensity_sum.amax()
        if maximum <= 0:
            raise RuntimeError(
                "POTMM produced no positive output intensity."
            )

        amplitude = torch.sqrt(
            intensity_sum / maximum
        )
        result = amplitude.cpu().numpy()

        metadata = {
            "wavelength_indices": selected_wavelength_indices,
            "wavelengths": tuple(
                float(self.wavelengths[index].detach().cpu())
                for index in selected_wavelength_indices
            ),
            "configured_wavelengths": tuple(
                float(value)
                for value in self.wavelengths.detach().cpu()
            ),
            "linear_phase_factors": tuple(phase_factors),
            "z": self.z,
            "pixel_size": self.pixel_size,
            "grid_size": self.grid_size,
            "grid_size_full": self.grid_size_full,
            "output_channels": int(matrix.shape[1]),
        }

        del intensity_sum, amplitude
        if return_metadata:
            return result, metadata
        return result


def Bigfunc(
    wavelengths=DEFAULT_WAVELENGTHS,
    z=300e-3,
    pixel_size=3.6e-6,
    grid_size=3000,
    aperture_rate=4,
    device_override=None,
    clear_cache_between_wavelengths=False,
):
    """Build and return the optimized POTMM closure and propagator."""

    processor = StreamingPOTMM8W(
        wavelengths=wavelengths,
        z=z,
        pixel_size=pixel_size,
        grid_size=grid_size,
        aperture_rate=aperture_rate,
        device_override=device_override,
        clear_cache_between_wavelengths=(
            clear_cache_between_wavelengths
        ),
    )

    return (
        processor.POTMM,
        processor.rayleigh_sommerfeld_tensor,
    )
