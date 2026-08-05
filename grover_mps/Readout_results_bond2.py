"""Dynamic field readout for flexible bond-2 POTMM simulations.

Unlike the legacy reader, this module does not use site-dependent W/L tables.
The wavelength centers and linear-phase positions are taken from metadata
returned by the flexible POTMM_8 call.
"""

import numpy as np
import torch


def _vertical_output_bounds(metadata, field_height, detector_slots=5):
    """Reproduce the original four-output vertical crop."""

    grid_size = int(metadata["grid_size"])
    separation = int(grid_size / detector_slots)
    center = field_height / 2

    start = int(
        center
        - detector_slots * separation / 2
        - separation / 6
    )
    end = int(
        center
        + (detector_slots - 1) * separation / 2
        - separation / 2 * 1.2
    )

    start = max(0, start)
    end = min(field_height, end)
    if end <= start:
        raise RuntimeError("The dynamic vertical readout crop is empty.")
    return start, end


def _default_wavelength_width(metadata):
    """Estimate one wavelength-bin width from the configured source list."""

    configured = np.asarray(
        metadata["configured_wavelengths"],
        dtype=np.float64,
    )
    configured = np.sort(np.unique(configured))
    if configured.size < 2:
        raise ValueError(
            "At least two configured wavelengths are needed to define "
            "the readout width for a single active wavelength."
        )
    return float(np.min(np.diff(configured)))


def _wavelength_pixel_bounds(centers, default_width_pixels):
    """Return non-overlapping pixel intervals around arbitrary centers."""

    centers = np.asarray(centers, dtype=np.float64)
    order = np.argsort(centers)
    sorted_centers = centers[order]

    sorted_bounds = []
    for position, center in enumerate(sorted_centers):
        if position == 0:
            left = center - default_width_pixels / 2
        else:
            left = (sorted_centers[position - 1] + center) / 2

        if position == len(sorted_centers) - 1:
            right = center + default_width_pixels / 2
        else:
            right = (center + sorted_centers[position + 1]) / 2

        sorted_bounds.append((left, right))

    bounds = [None] * len(sorted_bounds)
    for sorted_position, original_position in enumerate(order):
        bounds[original_position] = sorted_bounds[sorted_position]
    return bounds


def _reduce_roi(roi, reducer):
    if roi.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float32)

    roi = roi.to(torch.float32)
    if reducer == "max":
        return roi.amax()
    if reducer == "mean":
        return roi.mean()
    if reducer == "rms":
        return torch.sqrt(roi.square().mean())
    raise ValueError("reducer must be 'max', 'mean', or 'rms'.")


def readoutresults(
    optical_field,
    metadata,
    *,
    reducer="max",
):
    """Read ``[wavelength, output, input_row]`` from one optical field."""

    field = torch.as_tensor(optical_field)
    if field.ndim != 2:
        raise ValueError("optical_field must be a two-dimensional array.")

    wavelengths = np.asarray(
        metadata["wavelengths"],
        dtype=np.float64,
    )
    phase_factors = np.asarray(
        metadata["linear_phase_factors"],
        dtype=np.float64,
    )
    output_channels = int(metadata["output_channels"])
    z = float(metadata["z"])
    pixel_size = float(metadata["pixel_size"])

    if wavelengths.size == 0 or phase_factors.size == 0:
        raise ValueError(
            "POTMM metadata must contain active wavelengths and phases."
        )

    row_start, row_end = _vertical_output_bounds(
        metadata,
        field.shape[0],
    )
    vertical_edges = np.linspace(
        row_start,
        row_end,
        output_channels + 1,
    ).round().astype(int)

    result = torch.zeros(
        (
            len(wavelengths),
            output_channels,
            len(phase_factors),
        ),
        dtype=torch.float32,
    )

    center_column = field.shape[1] / 2
    wavelength_width = _default_wavelength_width(metadata)

    for input_row, phase_factor in enumerate(phase_factors):
        # phase_factor = pixel_size * spatial_frequency, so the Fourier
        # displacement in detector pixels is lambda*z*factor/pixel_size^2.
        centers = (
            center_column
            + wavelengths
            * z
            * phase_factor
            / pixel_size**2
        )
        default_width_pixels = abs(
            wavelength_width
            * z
            * phase_factor
            / pixel_size**2
        )
        wavelength_bounds = _wavelength_pixel_bounds(
            centers,
            default_width_pixels,
        )

        for wavelength_index, (left, right) in enumerate(
            wavelength_bounds
        ):
            col_start = max(0, int(round(left)))
            col_end = min(field.shape[1], int(round(right)))
            if col_end <= col_start:
                raise RuntimeError(
                    "A dynamic wavelength readout interval is empty."
                )

            for output_index in range(output_channels):
                output_start = vertical_edges[output_index]
                output_end = vertical_edges[output_index + 1]
                roi = field[
                    output_start:output_end,
                    col_start:col_end,
                ]
                result[
                    wavelength_index,
                    output_index,
                    input_row,
                ] = _reduce_roi(roi, reducer)

    return result


def getresults(
    raw_mps,
    all_one_calibration,
    ref=None,
    *,
    calibration_eps=1e-12,
    normalize=True,
):
    """Apply all-one gain calibration and decode the signed channels.

    ``ref`` is accepted for call compatibility but is intentionally ignored.
    No ideal Grover tensor is used to change signs or amplitudes.
    """

    del ref
    if len(raw_mps) != len(all_one_calibration):
        raise ValueError(
            "raw_mps and all_one_calibration must have equal lengths."
        )

    calibrated = []
    for measured, calibration in zip(
        raw_mps,
        all_one_calibration,
    ):
        calibration = calibration.to(
            device=measured.device,
            dtype=measured.dtype,
        )
        if measured.shape != calibration.shape:
            raise ValueError(
                f"Readout shape {tuple(measured.shape)} does not match "
                f"calibration shape {tuple(calibration.shape)}."
            )

        valid = calibration.abs() > calibration_eps
        value = torch.zeros_like(measured)
        value[valid] = measured[valid] / calibration[valid]
        calibrated.append(value)

    decoded = [
        torch.stack(
            [
                tensor[:, 0, :] - tensor[:, 2, :],
                tensor[:, 1, :] - tensor[:, 3, :],
            ],
            dim=1,
        )
        for tensor in calibrated
    ]

    if normalize:
        maximum = max(tensor.abs().amax() for tensor in decoded)
        if maximum > calibration_eps:
            decoded = [tensor / maximum for tensor in decoded]

    return decoded
