# Spectrum Viewer

A terminal-based ASTM G173-03 solar spectrum viewer that renders high-resolution plots using Unicode braille characters.

## Features

- Fetches standard solar reference spectra (ASTM G173-03) via pvlib
- Braille character rendering for 2x4 sub-cell resolution (inspired by btop)
- Full visible-spectrum color mode using ANSI 24-bit true color
- Black-and-white mode for terminals without color support
- Configurable wavelength range (default: 250–1050 nm)
- Choose between global tilt, direct normal, or extraterrestrial components

## Installation

```bash
pip install -e .
```

## Usage

```bash
# Default: global spectrum, 250-1050nm, color mode
spectrum

# Black and white mode
spectrum --no-color

# Direct normal irradiance, custom range
spectrum --component direct --wl-min 300 --wl-max 800

# Extraterrestrial spectrum with custom dimensions
spectrum --component extraterrestrial --width 120 --height 30

# Custom title
spectrum --title "My Solar Spectrum"
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--wl-min` | 250 | Minimum wavelength (nm) |
| `--wl-max` | 1050 | Maximum wavelength (nm) |
| `--component` | global | Spectrum component: `global`, `direct`, `extraterrestrial` |
| `--no-color` | off | Disable color output |
| `--width` | auto | Plot width in columns |
| `--height` | auto | Plot height in rows |
| `--title` | auto | Custom plot title |

## Running Tests

```bash
pip install -e ".[test]"
pytest tests/
```

## How It Works

The viewer uses pvlib's `spectrum.get_reference_spectra()` to retrieve ASTM G173-03 standard solar irradiance data. The data is rendered using Unicode braille characters (U+2800–U+28FF), where each terminal character cell encodes a 2×4 pixel grid. In color mode, each column is tinted with the approximate visible-spectrum color of its corresponding wavelength using ANSI 24-bit escape codes.
