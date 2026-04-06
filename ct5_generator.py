"""
CT5 Correction File Generator — Creates SCANLAB .ct5 correction files
using the same algorithm as SCANLAB's correXionPro.

Algorithm (from SCANLAB documentation):
    C_new[i,j] = C_orig[i,j] - K * error[i,j]

Where:
    C_orig = base correction file values (REQUIRED — the file loaded when crosses were burned)
    K = calibration factor (bits/mm)
    error = measured_position - nominal_position
    C_new = corrected output values

The base file is MANDATORY. The scan measures residual error on top of
the base correction. We subtract that error (in bits) from the base values.

Usage:
    python ct5_generator.py coords.txt --base current.ct5 -o improved.ct5
    python ct5_generator.py --info existing.ct5

The coordinates file format (from galvo_correction.py):
    // original x    original y    real x    real y
    -76.95160       -84.64676     -76.58054  -76.74362
    ...
"""
import argparse
import struct
import sys
import os
import numpy as np
from scipy.interpolate import RBFInterpolator


# CT5 format constants
GRID_SIZE = 257
GRID_POINTS = GRID_SIZE * GRID_SIZE  # 66049
HEADER_SIZE = 68
MAX_BITS = 1048575  # 2^20 - 1
CENTER_BITS = 524288  # 2^19


def read_coordinates(path):
    """Read nominal/measured coordinate pairs from galvo_correction.py output."""
    nominal = []
    measured = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('//'):
                continue
            parts = line.split('\t')
            if len(parts) >= 4:
                try:
                    nom_x, nom_y = float(parts[0]), float(parts[1])
                    meas_x, meas_y = float(parts[2]), float(parts[3])
                    nominal.append((nom_x, nom_y))
                    measured.append((meas_x, meas_y))
                except ValueError:
                    continue
    return np.array(nominal), np.array(measured)


def mm_to_bits(mm_val, field_half_mm, max_bits=MAX_BITS):
    """Convert mm position (centered at 0) to bit position (0 to max_bits)."""
    normalized = (mm_val + field_half_mm) / (2 * field_half_mm)
    return normalized * max_bits


def bits_to_mm(bits_val, field_half_mm, max_bits=MAX_BITS):
    """Convert bit position to mm position (centered at 0)."""
    normalized = bits_val / max_bits
    return normalized * (2 * field_half_mm) - field_half_mm


def read_ct5(path):
    """Read a .ct5 file and return header info + grids."""
    data = open(path, 'rb').read()
    header = data[:HEADER_SIZE]

    bits_per_mm = struct.unpack_from('<i', header, 4)[0]
    version = struct.unpack_from('<i', header, 40)[0]

    n = GRID_POINTS
    offset = HEADER_SIZE
    x_grid = np.frombuffer(data[offset:offset + n * 4], dtype=np.int32).reshape(GRID_SIZE, GRID_SIZE)
    offset += n * 4
    y_grid = np.frombuffer(data[offset:offset + n * 4], dtype=np.int32).reshape(GRID_SIZE, GRID_SIZE)

    return bits_per_mm, version, x_grid, y_grid


def build_corrected_grid(base_x, base_y, nominal, measured, bits_per_mm, smoothing=1.0):
    """Apply SCANLAB's correXionPro algorithm:

        C_new[i,j] = C_orig[i,j] - K * error[i,j]

    Where error = measured - nominal (how much the beam missed by).

    The base file (C_orig) was loaded when the crosses were burned.
    The scan measures where crosses actually landed (measured) vs where
    they should have been (nominal). The error at each grid node is
    interpolated from the sparse measurement points using piecewise
    linear (RBF) interpolation.
    """
    x_grid = base_x.copy()
    y_grid = base_y.copy()

    # Compute error at each measurement point: error = measured - nominal
    error = measured - nominal  # shape (N, 2)

    # Build interpolators to spread sparse errors across the full 257x257 grid
    # correXionPro uses piecewise linear; RBF with smoothing is equivalent
    rbf_err_x = RBFInterpolator(nominal, error[:, 0], kernel='thin_plate_spline', smoothing=smoothing)
    rbf_err_y = RBFInterpolator(nominal, error[:, 1], kernel='thin_plate_spline', smoothing=smoothing)

    # Data range for fade-out (prevent wild extrapolation outside measured area)
    data_range_x = float(np.max(np.abs(nominal[:, 0])))
    data_range_y = float(np.max(np.abs(nominal[:, 1])))
    margin = 1.1

    # Field half in mm
    field_half_mm = MAX_BITS / (2.0 * bits_per_mm)

    # For each grid node, compute the commanded mm position (uniform input grid),
    # interpolate the error at that position, and subtract it from the base value
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            # Commanded position for this grid node (uniform input grid)
            # Grid covers the full 20-bit range: -field_half to +field_half
            cmd_x_mm = -field_half_mm + c * (2 * field_half_mm / (GRID_SIZE - 1))
            cmd_y_mm = -field_half_mm + r * (2 * field_half_mm / (GRID_SIZE - 1))

            # Fade to zero outside measured area
            fx = max(0.0, 1.0 - max(0.0, (abs(cmd_x_mm) - data_range_x * margin) / (data_range_x * 0.3)))
            fy = max(0.0, 1.0 - max(0.0, (abs(cmd_y_mm) - data_range_y * margin) / (data_range_y * 0.3)))
            fade = fx * fy

            if fade < 0.001:
                continue  # no correction outside measured area

            # Interpolate error at this grid node's commanded position
            point = np.array([[cmd_x_mm, cmd_y_mm]])
            err_x_mm = float(rbf_err_x(point)[0]) * fade
            err_y_mm = float(rbf_err_y(point)[0]) * fade

            # Apply correXionPro formula: C_new = C_orig - K * error
            x_grid[r, c] = max(0, min(MAX_BITS, int(base_x[r, c]) - int(round(err_x_mm * bits_per_mm))))
            y_grid[r, c] = max(0, min(MAX_BITS, int(base_y[r, c]) - int(round(err_y_mm * bits_per_mm))))

    return x_grid, y_grid


def build_header(bits_per_mm=3227):
    """Build 68-byte CT5 header."""
    header = bytearray(HEADER_SIZE)
    # offset 4: bits_per_mm (calibration factor Kxy)
    struct.pack_into('<i', header, 4, bits_per_mm)
    # offset 40: format version (30000001 for calibrated)
    struct.pack_into('<i', header, 40, 30000001)
    # offset 44: dimension (3 = includes 2D data)
    struct.pack_into('<i', header, 44, 3)
    # offset 52: -1 (checksum/sentinel)
    struct.pack_into('<i', header, 52, -1)
    return bytes(header)


def write_ct5(path, x_grid, y_grid, bits_per_mm=3227):
    """Write a .ct5 correction file."""
    header = build_header(bits_per_mm)

    # Secondary head grids (unused — all center)
    secondary = np.full((GRID_SIZE, GRID_SIZE), CENTER_BITS, dtype=np.int32)

    with open(path, 'wb') as f:
        f.write(header)
        f.write(x_grid.tobytes())
        f.write(y_grid.tobytes())
        f.write(secondary.tobytes())
        f.write(secondary.tobytes())

    total = HEADER_SIZE + GRID_POINTS * 4 * 4
    actual = os.path.getsize(path)
    assert actual == total, f"File size mismatch: {actual} vs expected {total}"


def show_info(path):
    """Display info about a .ct5 file."""
    bits_per_mm, version, x_grid, y_grid = read_ct5(path)

    print(f"CT5 File: {os.path.basename(path)}")
    print(f"  Size:        {os.path.getsize(path):,} bytes")
    print(f"  bits/mm:     {bits_per_mm}")
    print(f"  Version:     {version}")
    print(f"  Grid:        {GRID_SIZE}x{GRID_SIZE}")
    print(f"  X range:     {x_grid.min()} to {x_grid.max()}")
    print(f"  Y range:     {y_grid.min()} to {y_grid.max()}")

    if bits_per_mm > 0:
        field_mm = MAX_BITS / bits_per_mm
        print(f"  Field:       ~{field_mm:.1f} mm")

    # Compare to 1:1 to show correction magnitude
    from pathlib import Path
    ct5_1to1 = Path(r"C:\Program Files\NRG LightSync\NRG LightSync 1.9.51.5\Cor_1to1.ct5")
    if ct5_1to1.exists():
        _, _, x_1to1, y_1to1 = read_ct5(str(ct5_1to1))
        dx = (x_grid.astype(np.float64) - x_1to1.astype(np.float64))
        dy = (y_grid.astype(np.float64) - y_1to1.astype(np.float64))
        if bits_per_mm > 0:
            dx_mm = dx / bits_per_mm
            dy_mm = dy / bits_per_mm
            dist_mm = np.sqrt(dx_mm ** 2 + dy_mm ** 2)
            print(f"  Avg correction: {dist_mm.mean():.4f} mm")
            print(f"  Max correction: {dist_mm.max():.4f} mm")
            print(f"  Center correction: dX={dx_mm[128, 128]:.4f} dY={dy_mm[128, 128]:.4f} mm")


def main():
    parser = argparse.ArgumentParser(
        description="CT5 Correction File Generator (correXionPro-compatible)")
    parser.add_argument("input", help="Coordinates file (.txt) or .ct5 file for --info")
    parser.add_argument("-o", "--output", help="Output .ct5 file path")
    parser.add_argument("--bits-per-mm", type=int, default=3227,
                        help="Galvo calibration factor Kxy (default: 3227)")
    parser.add_argument("--base", required=False,
                        help="Base .ct5 file (REQUIRED for correction — the file loaded when crosses were burned)")
    parser.add_argument("--info", action="store_true",
                        help="Show info about a .ct5 file (no generation)")
    parser.add_argument("--smoothing", type=float, default=1.0,
                        help="RBF smoothing factor (default: 1.0)")
    args = parser.parse_args()

    if args.info:
        show_info(args.input)
        return

    if not args.base:
        print("ERROR: --base is required. Provide the .ct5 file that was loaded")
        print("       on the galvo when the crosses were burned.")
        print("       Example: --base current_correction.ct5")
        sys.exit(1)

    if not args.output:
        base = os.path.splitext(args.input)[0]
        args.output = base + "_corrected.ct5"

    # Read calibration data
    print(f"Reading coordinates: {args.input}")
    nominal, measured = read_coordinates(args.input)
    print(f"  Points: {len(nominal)}")
    print(f"  Nominal range X: [{nominal[:, 0].min():.2f}, {nominal[:, 0].max():.2f}] mm")
    print(f"  Nominal range Y: [{nominal[:, 1].min():.2f}, {nominal[:, 1].max():.2f}] mm")

    error = measured - nominal
    print(f"  Avg error: {np.sqrt((error ** 2).sum(axis=1)).mean():.4f} mm")
    print(f"  Max error: {np.sqrt((error ** 2).sum(axis=1)).max():.4f} mm")

    # Load base file
    print(f"\nBase file: {args.base}")
    base_bpm, _, base_x, base_y = read_ct5(args.base)
    base_x = base_x.copy()
    base_y = base_y.copy()
    print(f"  bits/mm: {base_bpm}")

    bits_per_mm = args.bits_per_mm
    field_half_mm = MAX_BITS / (2.0 * bits_per_mm)
    print(f"\n  Using bits/mm: {bits_per_mm}")
    print(f"  Field half: {field_half_mm:.2f} mm ({field_half_mm * 2:.2f} mm total)")

    # Build corrected grid: C_new = C_orig - K * error
    print(f"\nApplying correXionPro algorithm to {GRID_SIZE}x{GRID_SIZE} grid...")
    print(f"  Formula: C_new[i,j] = C_orig[i,j] - K * error[i,j]")
    print(f"  Smoothing: {args.smoothing}")

    x_grid, y_grid = build_corrected_grid(
        base_x, base_y, nominal, measured, bits_per_mm, args.smoothing
    )

    # Write
    print(f"\nWriting: {args.output}")
    write_ct5(args.output, x_grid, y_grid, bits_per_mm)
    print(f"  Size: {os.path.getsize(args.output):,} bytes")

    # Verify
    show_info(args.output)
    print("\nDone.")


if __name__ == "__main__":
    main()
