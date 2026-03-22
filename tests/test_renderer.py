import pytest

from spectrum_viewer.renderer import (
    BrailleCanvas,
    format_output,
    render_axes,
    render_spectrum,
    wavelength_to_rgb,
)


BLANK_BRAILLE = "\u2800"


def test_braille_canvas_init():
    canvas = BrailleCanvas(10, 5)
    assert canvas.pixel_width == 20
    assert canvas.pixel_height == 20
    lines = canvas.render()
    assert len(lines) == 5
    for line in lines:
        assert len(line) == 10
        assert all(ch == BLANK_BRAILLE for ch in line)


def test_braille_canvas_set_pixel():
    canvas = BrailleCanvas(2, 2)
    canvas.set_pixel(0, 0)
    ch = canvas.get_char(0, 0)
    assert ch != BLANK_BRAILLE
    assert ch == chr(0x2800 | (1 << 0))

    # Out-of-bounds should not raise
    canvas.set_pixel(-1, 0)
    canvas.set_pixel(100, 100)


def test_braille_canvas_clear():
    canvas = BrailleCanvas(3, 3)
    canvas.set_pixel(0, 0)
    canvas.set_pixel(2, 5)
    canvas.clear()
    lines = canvas.render()
    for line in lines:
        assert all(ch == BLANK_BRAILLE for ch in line)


def test_wavelength_to_rgb_visible():
    r, g, b = wavelength_to_rgb(550)
    assert g > r
    assert g > b

    r, g, b = wavelength_to_rgb(650)
    assert r > g
    assert r > b

    r, g, b = wavelength_to_rgb(450)
    assert b > r
    assert b > g


def test_wavelength_to_rgb_outside_visible():
    assert wavelength_to_rgb(300) == (255, 0, 255)
    assert wavelength_to_rgb(800) == (50, 0, 0)


def test_render_spectrum_basic():
    wavelengths = [400, 500, 600]
    irradiances = [1.0, 2.0, 0.5]
    lines = render_spectrum(wavelengths, irradiances, width=40, height=10,
                            color=False)
    assert len(lines) == 10
    for line in lines:
        assert len(line) == 40


def test_render_spectrum_color():
    wavelengths = [400, 500, 600]
    irradiances = [1.0, 2.0, 0.5]
    lines = render_spectrum(wavelengths, irradiances, width=40, height=10,
                            color=True)
    assert len(lines) == 10
    combined = "".join(lines)
    assert "\033[38;2;" in combined


def test_render_axes():
    result = render_axes(250, 1050, 1.5, 80, 20)
    assert len(result["x_axis"]) == 80
    assert len(result["y_labels"]) == 20


def test_format_output():
    plot_lines = ["x" * 40 for _ in range(10)]
    axis_info = {
        "y_labels": ["1.5"] + [""] * 8 + ["0"],
        "y_label_width": 3,
        "x_axis": " " * 40,
        "x_label": "wavelength (nm)".center(40),
    }
    result = format_output(plot_lines, axis_info, title="Test Title")
    assert isinstance(result, str)
    assert "Test Title" in result
