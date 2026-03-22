"""CLI entry point for the spectrum viewer."""

import argparse
import sys


def main():
    """Parse arguments, fetch spectrum data, and render to stdout."""
    parser = argparse.ArgumentParser(
        description="Terminal-based solar spectrum viewer with braille rendering"
    )
    parser.add_argument(
        "file", nargs="?", default=None,
        help="Path to a CSV/TSV spectrum file (default: ASTM G173-03)"
    )
    parser.add_argument(
        "--wl-min", type=float, default=None,
        help="Minimum wavelength in nm (default: 250 for ASTM, full range for files)"
    )
    parser.add_argument(
        "--wl-max", type=float, default=None,
        help="Maximum wavelength in nm (default: 1050 for ASTM, full range for files)"
    )
    parser.add_argument(
        "--component", type=str, default="global",
        choices=["global", "direct", "extraterrestrial"],
        help="Spectrum component for ASTM data (default: global)"
    )
    parser.add_argument(
        "--wl-col", type=int, default=None,
        help="Wavelength column index for file input (default: 0)"
    )
    parser.add_argument(
        "--irr-col", type=int, default=None,
        help="Irradiance/intensity column index for file input (default: 1)"
    )
    parser.add_argument(
        "--skip-rows", type=int, default=0,
        help="Additional data rows to skip in file input"
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="Disable color output (black-and-white mode)"
    )
    parser.add_argument(
        "--width", type=int, default=None,
        help="Override plot width in columns"
    )
    parser.add_argument(
        "--height", type=int, default=None,
        help="Override plot height in rows"
    )
    parser.add_argument(
        "--fill", action="store_true",
        help="Fill area under the curve (btop style)"
    )
    parser.add_argument(
        "--overlay", action="append", default=None,
        metavar="NAME",
        help="Overlay a response curve (photopic, pv, par). Repeatable."
    )
    parser.add_argument(
        "--title", type=str, default=None,
        help="Custom title (default: auto-generated)"
    )
    args = parser.parse_args()

    from .fetcher import fetch_reference_spectra, load_spectrum_file
    from .renderer import (
        format_metrics, format_output, render_axes, render_spectrum,
    )
    from .responses import compute_weighted_integral, get_response

    try:
        if args.file:
            data = load_spectrum_file(
                args.file,
                wl_col=args.wl_col,
                irr_col=args.irr_col,
                skip_rows=args.skip_rows,
            )
            if args.wl_min is not None or args.wl_max is not None:
                wl_min = args.wl_min or data.index.min()
                wl_max = args.wl_max or data.index.max()
                data = data.loc[wl_min:wl_max]
        else:
            wl_min = args.wl_min or 250.0
            wl_max = args.wl_max or 1050.0
            data = fetch_reference_spectra(wl_min, wl_max, args.component)
    except Exception as e:
        print(f"Error loading spectrum data: {e}", file=sys.stderr)
        sys.exit(1)

    import shutil

    wavelengths = data.index.values
    irradiances = data.values

    if args.title:
        title = args.title
    elif args.file:
        import os
        title = os.path.basename(args.file)
    else:
        title = f"{args.component.capitalize()} Solar Spectrum"
    use_color = not args.no_color

    term_size = shutil.get_terminal_size()
    plot_height = args.height or max(10, term_size.lines - 6)

    # Compute y-label width so the plot + labels fit the terminal
    irr_max = irradiances.max()
    y_label_width = len(f"{irr_max:.4g}")
    plot_width = args.width or (term_size.columns - y_label_width - 2)

    # Load overlay response curves
    overlay_responses = []
    if args.overlay:
        for name in args.overlay:
            try:
                overlay_responses.append(get_response(name))
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                sys.exit(1)

    plot_lines = render_spectrum(
        wavelengths, irradiances,
        width=plot_width, height=plot_height,
        color=use_color, fill=args.fill,
        overlays=overlay_responses or None,
    )

    axis_info = render_axes(
        wavelengths.min(), wavelengths.max(),
        irr_max, plot_width, plot_height,
    )

    output = format_output(plot_lines, axis_info, title=title)
    print(output)

    # Compute and display metrics for overlays
    if overlay_responses:
        total_width = y_label_width + 1 + plot_width
        metrics = []
        for resp in overlay_responses:
            m = compute_weighted_integral(wavelengths, irradiances, resp)
            metrics.append(m)
        panel = format_metrics(metrics, total_width, color=use_color)
        print("\n".join(panel))


if __name__ == "__main__":
    main()
