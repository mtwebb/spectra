import numpy as np
import pytest

from spectrum_viewer.responses import (
    compute_weighted_integral,
    get_response,
    interpolate_response,
    list_responses,
)


def test_list_responses():
    names = list_responses()
    assert "photopic" in names
    assert "pv" in names
    assert "par" in names


def test_get_response_valid():
    r = get_response("photopic")
    assert r["name"] == "photopic"
    assert len(r["wavelengths"]) == len(r["values"])


def test_get_response_invalid():
    with pytest.raises(ValueError):
        get_response("nonexistent")


def test_interpolate_response():
    r = get_response("par")
    target = np.array([350, 400, 550, 700, 750])
    result = interpolate_response(r, target)
    assert len(result) == 5
    assert result[0] == 0.0
    assert result[1] == 1.0
    assert result[2] == 1.0
    assert result[3] == 1.0
    assert result[4] == 0.0


def test_compute_weighted_integral():
    wavelengths = np.arange(400, 701, 10.0)
    irradiances = np.ones_like(wavelengths)
    r = get_response("par")
    result = compute_weighted_integral(wavelengths, irradiances, r)
    assert result["name"] == "par"
    assert result["value"] > 0
    assert "UV" in result["band_fractions"]
    assert "visible" in result["band_fractions"]
    assert "IR" in result["band_fractions"]
    assert result["band_fractions"]["visible"] > 0.9
