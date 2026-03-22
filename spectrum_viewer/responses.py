"""Built-in spectral response curves and weighted integral computation."""

import numpy as np


BUILTIN_RESPONSES = {
    "photopic": {
        "name": "photopic",
        "description": "CIE 1924 photopic luminous efficiency V(λ)",
        "wavelengths": [
            380, 390, 400, 410, 420, 430, 440, 450, 460, 470,
            480, 490, 500, 510, 520, 530, 540, 550, 560, 570,
            580, 590, 600, 610, 620, 630, 640, 650, 660, 670,
            680, 690, 700, 710, 720, 730, 740, 750, 760, 770,
        ],
        "values": [
            0.0000, 0.0001, 0.0004, 0.0012, 0.0040,
            0.0116, 0.0230, 0.0380, 0.0600, 0.0910,
            0.1390, 0.2080, 0.3230, 0.5030, 0.7100,
            0.8620, 0.9540, 0.9950, 0.9950, 0.9520,
            0.8700, 0.7570, 0.6310, 0.5030, 0.3810,
            0.2650, 0.1750, 0.1070, 0.0610, 0.0320,
            0.0170, 0.0082, 0.0041, 0.0021, 0.0010,
            0.0005, 0.0003, 0.0001, 0.0001, 0.0000,
        ],
        "unit": "photopic lm/m²",
    },
    "pv": {
        "name": "pv",
        "description": "Approximate crystalline silicon PV spectral response",
        "wavelengths": [
            300, 350, 400, 450, 500, 550, 600, 650, 700, 750,
            800, 850, 900, 950, 1000, 1050, 1100, 1150,
        ],
        "values": [
            0.0, 0.15, 0.55, 0.75, 0.85,
            0.90, 0.93, 0.95, 0.96, 0.97,
            0.97, 0.95, 0.90, 0.80, 0.60,
            0.35, 0.10, 0.0,
        ],
        "unit": "PV-weighted W/m²",
    },
    "par": {
        "name": "par",
        "description": "Photosynthetically Active Radiation (400-700 nm)",
        "wavelengths": [380, 400, 700, 720],
        "values": [0.0, 1.0, 1.0, 0.0],
        "unit": "PAR W/m²",
    },
}


def get_response(name):
    """Return a built-in response curve by name.

    Raises ValueError if the name is not found.
    """
    if name not in BUILTIN_RESPONSES:
        available = ", ".join(sorted(BUILTIN_RESPONSES))
        raise ValueError(
            f"Unknown response curve '{name}'. "
            f"Available: {available}"
        )
    return BUILTIN_RESPONSES[name]


def list_responses():
    """Return list of available built-in response curve names."""
    return list(BUILTIN_RESPONSES.keys())


def interpolate_response(response, target_wavelengths):
    """Interpolate a response curve to match the given wavelength grid.

    Uses numpy interp. Values outside the response range are set to 0.
    Returns a numpy array of response values at each target wavelength.
    """
    target_wl = np.asarray(target_wavelengths, dtype=float)
    resp_wl = np.asarray(response["wavelengths"], dtype=float)
    resp_val = np.asarray(response["values"], dtype=float)

    interpolated = np.interp(target_wl, resp_wl, resp_val, left=0.0, right=0.0)
    return interpolated


def compute_weighted_integral(wavelengths, irradiances, response):
    """Compute the integral of irradiance * response over wavelength.

    Uses numpy trapezoid integration.
    Returns a dict with:
      - "value": the integrated value (float)
      - "unit": the response curve's unit string
      - "name": the response curve's name
      - "band_fractions": dict with UV (<400nm), visible (400-700nm), IR (>700nm)
         fractions of the weighted integral
    """
    wl = np.asarray(wavelengths, dtype=float)
    irr = np.asarray(irradiances, dtype=float)
    resp_values = interpolate_response(response, wl)

    weighted = irr * resp_values

    try:
        trapz = np.trapezoid
    except AttributeError:
        trapz = np.trapz

    total = float(trapz(weighted, wl))

    uv_mask = wl < 400.0
    vis_mask = (wl >= 400.0) & (wl <= 700.0)
    ir_mask = wl > 700.0

    if abs(total) > 0:
        uv_frac = float(trapz(weighted[uv_mask], wl[uv_mask])) / total if uv_mask.any() else 0.0
        vis_frac = float(trapz(weighted[vis_mask], wl[vis_mask])) / total if vis_mask.any() else 0.0
        ir_frac = float(trapz(weighted[ir_mask], wl[ir_mask])) / total if ir_mask.any() else 0.0
    else:
        uv_frac = 0.0
        vis_frac = 0.0
        ir_frac = 0.0

    return {
        "value": total,
        "unit": response["unit"],
        "name": response["name"],
        "band_fractions": {
            "UV": uv_frac,
            "visible": vis_frac,
            "IR": ir_frac,
        },
    }
