import csv
import io

import pvlib.spectrum
import pandas as pd


_VALID_COMPONENTS = ["extraterrestrial", "global", "direct"]

_COMPONENT_COLUMNS = {
    "extraterrestrial": "extraterrestrial",
    "global": "global",
    "direct": "direct",
}


def get_available_components():
    """Return list of valid spectrum component names."""
    return list(_VALID_COMPONENTS)


def fetch_reference_spectra(wl_min=250.0, wl_max=1050.0, component="global"):
    """Fetch ASTM G173-03 reference spectrum data.

    Parameters
    ----------
    wl_min : float
        Minimum wavelength in nm.
    wl_max : float
        Maximum wavelength in nm.
    component : str
        One of "global", "direct", or "extraterrestrial".

    Returns
    -------
    pandas.Series
        Irradiance values (W/m²/nm) indexed by wavelength (nm).

    Raises
    ------
    ValueError
        If component is not a valid name.
    """
    if component not in _VALID_COMPONENTS:
        raise ValueError(
            f"Invalid component {component!r}. "
            f"Must be one of {_VALID_COMPONENTS}"
        )

    spectra = pvlib.spectrum.get_reference_spectra()
    column = _COMPONENT_COLUMNS[component]
    series = spectra[column]
    return series.loc[wl_min:wl_max]


def _is_numeric(value):
    """Check if a string can be parsed as a float."""
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def load_spectrum_file(path, wl_col=None, irr_col=None, skip_rows=0):
    """Load spectrum data from a CSV/TSV file.

    Auto-detects delimiter (comma, tab, space, semicolon) and skips
    comment lines starting with '#' and non-numeric header rows.

    Parameters
    ----------
    path : str
        Path to the spectrum data file.
    wl_col : int or None
        Column index for wavelength (default: auto-detect first two
        numeric columns, use column 0).
    irr_col : int or None
        Column index for irradiance (default: auto-detect, use column 1).
    skip_rows : int
        Additional rows to skip after comments/headers.

    Returns
    -------
    pandas.Series
        Irradiance values indexed by wavelength.
    """
    with open(path) as f:
        raw_lines = f.readlines()

    # Strip comment lines
    lines = []
    for line in raw_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(line)

    if not lines:
        raise ValueError(f"No data found in {path}")

    # Detect delimiter from the first non-comment line
    sample = lines[0]
    dialect = None
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t; ")
    except csv.Error:
        pass
    delimiter = dialect.delimiter if dialect else ","

    # Parse all lines, skipping non-numeric header rows
    data_rows = []
    skipped_headers = 0
    for line in lines:
        parts = line.strip().split(delimiter)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) >= 2 and _is_numeric(parts[0]) and _is_numeric(parts[1]):
            if skipped_headers >= skip_rows:
                data_rows.append([float(p) for p in parts if _is_numeric(p)])
            else:
                skipped_headers += 1
        elif not data_rows:
            skipped_headers += 1

    if not data_rows:
        raise ValueError(f"No numeric data found in {path}")

    # Determine column indices
    n_cols = min(len(row) for row in data_rows)
    wl_idx = wl_col if wl_col is not None else 0
    irr_idx = irr_col if irr_col is not None else 1

    if wl_idx >= n_cols or irr_idx >= n_cols:
        raise ValueError(
            f"Column index out of range: file has {n_cols} columns, "
            f"requested wl_col={wl_idx}, irr_col={irr_idx}"
        )

    wavelengths = [row[wl_idx] for row in data_rows]
    irradiances = [row[irr_idx] for row in data_rows]

    series = pd.Series(irradiances, index=wavelengths)
    series.index.name = "wavelength"
    series = series.sort_index()
    return series
