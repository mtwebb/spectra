"""Braille-based terminal renderer for spectrum data.

Renders spectrum plots using Unicode braille characters for high-resolution
terminal graphics, inspired by btop's graph rendering approach.
"""

import shutil

import numpy as np


# Braille dot bit positions: maps (column, row) to bit index.
# Each braille character is a 2x4 dot grid:
#   (0,0) (1,0)    bit 0  bit 3
#   (0,1) (1,1)    bit 1  bit 4
#   (0,2) (1,2)    bit 2  bit 5
#   (0,3) (1,3)    bit 6  bit 7
_BRAILLE_DOT_BIT = {
    (0, 0): 0,
    (0, 1): 1,
    (0, 2): 2,
    (1, 0): 3,
    (1, 1): 4,
    (1, 2): 5,
    (0, 3): 6,
    (1, 3): 7,
}

_BRAILLE_BASE = 0x2800


class BrailleCanvas:
    """A canvas that uses Unicode braille characters for pixel-level rendering.

    Each terminal character cell maps to a 2-wide x 4-tall dot grid,
    giving a pixel resolution of (width*2) x (height*4).
    """

    def __init__(self, width, height):
        """Initialize a braille canvas.

        Args:
            width: Width in terminal character cells.
            height: Height in terminal character cells.
        """
        self.width = width
        self.height = height
        self.pixel_width = width * 2
        self.pixel_height = height * 4
        self._grid = [[0] * width for _ in range(height)]

    def set_pixel(self, x, y):
        """Set a single pixel at braille-resolution coordinates.

        Args:
            x: Horizontal pixel position in [0, width*2).
            y: Vertical pixel position in [0, height*4). y=0 is the top.
        """
        if x < 0 or x >= self.pixel_width or y < 0 or y >= self.pixel_height:
            return
        cx = x // 2
        cy = y // 4
        local_x = x % 2
        local_y = y % 4
        bit = _BRAILLE_DOT_BIT[(local_x, local_y)]
        self._grid[cy][cx] |= (1 << bit)

    def get_char(self, cx, cy):
        """Return the braille Unicode character for cell (cx, cy).

        Args:
            cx: Character cell column.
            cy: Character cell row.

        Returns:
            A single braille Unicode character.
        """
        return chr(_BRAILLE_BASE + self._grid[cy][cx])

    def render(self):
        """Render the canvas to a list of strings.

        Returns:
            A list of strings, one per row of character cells.
        """
        lines = []
        for cy in range(self.height):
            line = "".join(chr(_BRAILLE_BASE + self._grid[cy][cx])
                           for cx in range(self.width))
            lines.append(line)
        return lines

    def clear(self):
        """Reset all cells to 0."""
        self._grid = [[0] * self.width for _ in range(self.height)]


def wavelength_to_rgb(wavelength_nm):
    """Convert a wavelength in nanometers to an (r, g, b) tuple.

    Uses a standard piecewise linear approximation for the visible spectrum
    with intensity falloff at the edges.

    Args:
        wavelength_nm: Wavelength in nanometers.

    Returns:
        Tuple of (r, g, b) with values in 0-255.
    """
    wl = wavelength_nm

    if wl < 380:
        return (255, 0, 255)

    if wl > 780:
        return (50, 0, 0)

    if wl < 440:
        r = -(wl - 440) / (440 - 380)
        g = 0.0
        b = 1.0
    elif wl < 490:
        r = 0.0
        g = (wl - 440) / (490 - 440)
        b = 1.0
    elif wl < 510:
        r = 0.0
        g = 1.0
        b = -(wl - 510) / (510 - 490)
    elif wl < 580:
        r = (wl - 510) / (580 - 510)
        g = 1.0
        b = 0.0
    elif wl < 645:
        r = 1.0
        g = -(wl - 645) / (645 - 580)
        b = 0.0
    else:
        r = 1.0
        g = 0.0
        b = 0.0

    # Intensity falloff at edges of visible range
    if wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    elif wl > 700:
        factor = 0.3 + 0.7 * (780 - wl) / (780 - 700)
    else:
        factor = 1.0

    return (
        int(round(r * factor * 255)),
        int(round(g * factor * 255)),
        int(round(b * factor * 255)),
    )


def _draw_line(canvas, x0, y0, x1, y1):
    """Draw a line between two pixel coordinates using Bresenham's algorithm."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        canvas.set_pixel(x0, y0)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _quantize_to_columns(wavelengths, irradiances, n_cols):
    """Bin spectrum data into exactly n_cols columns.

    Each column gets the mean irradiance of all data points that fall into
    that wavelength bin. Returns arrays of length n_cols for column center
    wavelengths and binned irradiance values.
    """
    wl_min = wavelengths.min()
    wl_max = wavelengths.max()
    edges = np.linspace(wl_min, wl_max, n_cols + 1)
    bin_wl = (edges[:-1] + edges[1:]) / 2.0
    bin_irr = np.zeros(n_cols)

    bin_indices = np.digitize(wavelengths, edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_cols - 1)

    for i in range(n_cols):
        mask = bin_indices == i
        if mask.any():
            bin_irr[i] = irradiances[mask].mean()

    return bin_wl, bin_irr


def render_spectrum(wavelengths, irradiances, width=None, height=None,
                    color=True, fill=False, overlays=None):
    """Render a spectrum as a braille-character plot.

    Args:
        wavelengths: Array-like of wavelength values in nm.
        irradiances: Array-like of irradiance values.
        width: Terminal columns for the plot (default: terminal width - 8).
        height: Terminal rows for the plot (default: terminal height - 6,
                minimum 10).
        color: If True, color each column using ANSI 24-bit color based on
               the wavelength it represents.
        fill: If True, fill the area under the curve (btop style).
        overlays: Optional list of dicts, each with "wavelengths" and "values"
                  keys (response curves to overlay on the plot, scaled to the
                  plot height as a 0-1 normalized curve).

    Returns:
        A list of strings (one per row), ready to print.
    """
    term_size = shutil.get_terminal_size()
    if width is None:
        width = term_size.columns - 8
    if height is None:
        height = max(10, term_size.lines - 6)

    wavelengths = np.asarray(wavelengths, dtype=float)
    irradiances = np.asarray(irradiances, dtype=float)

    canvas = BrailleCanvas(width, height)

    wl_min = wavelengths.min()
    wl_max = wavelengths.max()

    # Quantize data into exactly width*2 pixel columns
    px_w = canvas.pixel_width
    px_h = canvas.pixel_height - 1

    col_wl, col_irr = _quantize_to_columns(wavelengths, irradiances, px_w)
    irr_max = col_irr.max()
    if irr_max == 0:
        irr_max = 1.0

    y_pixels = (px_h - (col_irr / irr_max) * px_h).astype(int)
    y_pixels = np.clip(y_pixels, 0, px_h)

    if fill:
        for x in range(px_w):
            y_top = int(y_pixels[x])
            for y in range(y_top, px_h + 1):
                canvas.set_pixel(x, y)
    else:
        for x in range(px_w):
            canvas.set_pixel(x, int(y_pixels[x]))
            if x > 0:
                _draw_line(canvas,
                           x - 1, int(y_pixels[x - 1]),
                           x, int(y_pixels[x]))

    # Draw overlay response curves (normalized 0-1, mapped to full height)
    if overlays:
        for overlay in overlays:
            resp_wl = np.asarray(overlay["wavelengths"], dtype=float)
            resp_val = np.asarray(overlay["values"], dtype=float)
            resp_interp = np.interp(col_wl, resp_wl, resp_val,
                                    left=0.0, right=0.0)
            resp_max = resp_interp.max()
            if resp_max > 0:
                resp_y = (px_h - (resp_interp / resp_max) * px_h).astype(int)
                resp_y = np.clip(resp_y, 0, px_h)
                for x in range(px_w):
                    canvas.set_pixel(x, int(resp_y[x]))
                    if x > 0:
                        _draw_line(canvas,
                                   x - 1, int(resp_y[x - 1]),
                                   x, int(resp_y[x]))

    lines = canvas.render()

    wl_range = wl_max - wl_min
    if not color:
        return lines

    colored_lines = []
    for line in lines:
        colored_chars = []
        for cx, ch in enumerate(line):
            col_wl_val = wl_min + (cx / max(width - 1, 1)) * wl_range
            r, g, b = wavelength_to_rgb(col_wl_val)
            colored_chars.append(f"\033[38;2;{r};{g};{b}m{ch}\033[0m")
        colored_lines.append("".join(colored_chars))

    return colored_lines


def render_axes(wl_min, wl_max, irr_max, width, height):
    """Generate simple text-based axis labels for a spectrum plot.

    Args:
        wl_min: Minimum wavelength in nm.
        wl_max: Maximum wavelength in nm.
        irr_max: Maximum irradiance value.
        width: Plot width in terminal columns.
        height: Plot height in terminal rows.

    Returns:
        A list of strings for the axis labels.
    """
    lines = []

    # Left-side irradiance labels (top value and 0)
    top_label = f"{irr_max:.4g}"
    bot_label = "0"
    label_width = max(len(top_label), len(bot_label))

    # Build side labels: top label on first row, bottom label on last row
    side_labels = [""] * height
    side_labels[0] = top_label.rjust(label_width)
    side_labels[-1] = bot_label.rjust(label_width)
    for i in range(1, height - 1):
        side_labels[i] = " " * label_width

    lines.append(("y_labels", side_labels, label_width))

    # Bottom wavelength axis
    tick_targets = [250, 400, 550, 700, 850, 1050]
    ticks = [t for t in tick_targets if wl_min <= t <= wl_max]

    if not ticks:
        n_ticks = min(6, width // 10)
        step = (wl_max - wl_min) / max(n_ticks - 1, 1)
        ticks = [wl_min + i * step for i in range(n_ticks)]

    wl_range = wl_max - wl_min
    if wl_range == 0:
        wl_range = 1.0

    axis_line = [" "] * width
    for tick in ticks:
        pos = int((tick - wl_min) / wl_range * (width - 1))
        pos = max(0, min(pos, width - 1))
        label = str(int(tick))
        start = pos - len(label) // 2
        if start + len(label) > width:
            start = width - len(label)
        for j, ch in enumerate(label):
            idx = start + j
            if 0 <= idx < width:
                axis_line[idx] = ch

    wl_axis = "".join(axis_line)
    wl_unit_label = "wavelength (nm)".center(width)

    return {
        "y_labels": side_labels,
        "y_label_width": label_width if side_labels else 0,
        "x_axis": wl_axis,
        "x_label": wl_unit_label,
    }


def format_metrics(metrics_list, width, color=True):
    """Format weighted integral metrics as a compact dashboard panel.

    Args:
        metrics_list: List of dicts from compute_weighted_integral().
        width: Total available width in columns.
        color: If True, use ANSI colors for the band fraction bars.

    Returns:
        A list of strings for the metrics panel.
    """
    if not metrics_list:
        return []

    lines = []
    lines.append("─" * width)

    for m in metrics_list:
        name = m["name"].upper()
        value = m["value"]
        unit = m["unit"]
        bands = m["band_fractions"]

        header = f" {name}: {value:.2f} {unit}"
        lines.append(header)

        bar_label = "  UV/Vis/IR: "
        bar_width = width - len(bar_label) - 1
        if bar_width < 10:
            bar_width = 10

        uv_w = int(bands["UV"] * bar_width)
        vis_w = int(bands["visible"] * bar_width)
        ir_w = bar_width - uv_w - vis_w

        if color:
            uv_bar = f"\033[38;2;255;0;255m{'█' * uv_w}\033[0m"
            vis_bar = f"\033[38;2;0;255;0m{'█' * vis_w}\033[0m"
            ir_bar = f"\033[38;2;50;0;0m{'█' * ir_w}\033[0m"
        else:
            uv_bar = "▓" * uv_w
            vis_bar = "█" * vis_w
            ir_bar = "░" * ir_w

        pct = (f"  {bands['UV']*100:4.1f}%"
               f" / {bands['visible']*100:4.1f}%"
               f" / {bands['IR']*100:4.1f}%")

        lines.append(bar_label + uv_bar + vis_bar + ir_bar)
        lines.append(pct)

    return lines


def format_output(plot_lines, axis_info, title="ASTM G173-03 Solar Spectrum"):
    """Combine title, plot, and axes into final output.

    Args:
        plot_lines: List of strings from render_spectrum().
        axis_info: Dict from render_axes().
        title: Title string for the plot.

    Returns:
        A single string ready to print.
    """
    output = []

    y_labels = axis_info.get("y_labels", [])
    y_width = axis_info.get("y_label_width", 0)
    x_axis = axis_info.get("x_axis", "")
    x_label = axis_info.get("x_label", "")

    # Title line
    total_width = y_width + 1 + len(plot_lines[0]) if plot_lines else 80
    output.append(title.center(total_width))
    output.append("")

    # Plot lines with y-axis labels
    for i, plot_line in enumerate(plot_lines):
        if i < len(y_labels) and y_labels[i]:
            prefix = y_labels[i] + " "
        else:
            prefix = " " * (y_width + 1)
        output.append(prefix + plot_line)

    # X-axis
    pad = " " * (y_width + 1)
    output.append(pad + x_axis)
    output.append(pad + x_label)

    return "\n".join(output)
