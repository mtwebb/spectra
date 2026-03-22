import os
import tempfile

import pytest
import pandas as pd

from spectrum_viewer.fetcher import (
    fetch_reference_spectra,
    get_available_components,
    load_spectrum_file,
)


def test_get_available_components():
    assert get_available_components() == ["extraterrestrial", "global", "direct"]


def test_fetch_reference_spectra_invalid_component():
    with pytest.raises(ValueError):
        fetch_reference_spectra(component="invalid")


def test_fetch_reference_spectra_default():
    result = fetch_reference_spectra()
    assert isinstance(result, pd.Series)
    assert result.index.min() >= 250
    assert result.index.max() <= 1050
    assert len(result) > 0


def test_fetch_reference_spectra_range():
    result = fetch_reference_spectra(wl_min=400, wl_max=700)
    assert result.index.min() >= 400
    assert result.index.max() <= 700
    assert len(result) > 0


def _write_tmp(content, suffix=".csv"):
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix, delete=False
    )
    f.write(content)
    f.close()
    return f.name


def test_load_spectrum_file_csv():
    path = _write_tmp("400,1.0\n500,2.0\n600,0.5\n")
    try:
        result = load_spectrum_file(path)
        assert isinstance(result, pd.Series)
        assert len(result) == 3
        assert result.index.min() == 400
        assert result.loc[500] == 2.0
    finally:
        os.unlink(path)


def test_load_spectrum_file_tsv():
    path = _write_tmp("400\t1.0\n500\t2.0\n600\t0.5\n", suffix=".tsv")
    try:
        result = load_spectrum_file(path)
        assert len(result) == 3
    finally:
        os.unlink(path)


def test_load_spectrum_file_with_headers():
    path = _write_tmp(
        "# Spectrometer output\nWavelength,Intensity\n400,1.0\n500,2.0\n"
    )
    try:
        result = load_spectrum_file(path)
        assert len(result) == 2
        assert result.index.min() == 400
    finally:
        os.unlink(path)


def test_load_spectrum_file_col_select():
    path = _write_tmp("400,1.0,0.5\n500,2.0,1.5\n600,0.5,0.3\n")
    try:
        result = load_spectrum_file(path, wl_col=0, irr_col=2)
        assert len(result) == 3
        assert result.loc[500] == 1.5
    finally:
        os.unlink(path)


def test_load_spectrum_file_empty():
    path = _write_tmp("# only comments\n")
    try:
        with pytest.raises(ValueError):
            load_spectrum_file(path)
    finally:
        os.unlink(path)


def test_load_spectrum_file_sorted():
    path = _write_tmp("600,0.5\n400,1.0\n500,2.0\n")
    try:
        result = load_spectrum_file(path)
        assert list(result.index) == [400, 500, 600]
    finally:
        os.unlink(path)
