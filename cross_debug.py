"""
Cross Detection Debug Tool — Visualizes how each cross centroid is detected.

Shows:
- The blob boundary
- The brightness-weighted centroid (what we currently use)
- The geometric intersection of the arms (line-fit method)
- The difference between the two

Usage:
    python cross_debug.py scan_image.jpg --grid 23x21 --step-size 7.69516
    python cross_debug.py scan_image.jpg --grid 23x21 --step-size 7.69516 --cross 10,5
"""
import argparse
import sys
import numpy as np
import cv2
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy import ndimage


def detect_cross_centers_debug(image_path, ncols, nrows, step_size=None):
    """Run cross detection and return detailed info for each cross."""
    from galvo_correction import (
        load_image, find_crosses, detect_grid, assign_grid_positions,
        analyze_image, detect_polarity,
    )

    gray, dpi = load_image(image_path)

    if step_size:
        result = analyze_image(image_path, ncols, nrows, step_size=step_size)
    else:
        result = analyze_image(image_path, ncols, nrows)

    # Get the binary image for blob analysis
    img8 = gray.astype(np.uint8) if gray.dtype == np.uint8 else \
           (gray / gray.max() * 255).astype(np.uint8) if gray.max() > 0 else \
           gray.astype(np.uint8)
    if not detect_polarity(gray):
        img8 = cv2.bitwise_not(img8)
    _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )

    return result, gray, binary, labels, stats, centroids, dpi


def compute_line_intersection(binary_crop):
    """Find the geometric intersection of the cross arms using line fitting.

    1. Find the horizontal arm pixels (middle rows)
    2. Find the vertical arm pixels (middle cols)
    3. Fit a line to each
    4. Compute intersection
    """
    h, w = binary_crop.shape
    cy, cx = h // 2, w // 2

    # Find all foreground pixels
    ys, xs = np.where(binary_crop > 0)
    if len(xs) < 10:
        return cx, cy, None, None

    # Separate horizontal and vertical arm pixels
    # Horizontal arm: pixels near the vertical center (within 25% of height)
    band_h = max(3, h // 4)
    h_mask = np.abs(ys - cy) < band_h
    h_xs, h_ys = xs[h_mask], ys[h_mask]

    # Vertical arm: pixels near the horizontal center (within 25% of width)
    band_w = max(3, w // 4)
    v_mask = np.abs(xs - cx) < band_w
    v_xs, v_ys = xs[v_mask], ys[v_mask]

    if len(h_xs) < 5 or len(v_xs) < 5:
        return cx, cy, None, None

    # Fit lines: horizontal arm → y = a1*x + b1, vertical arm → x = a2*y + b2
    try:
        # Horizontal arm: fit y as function of x
        h_coeffs = np.polyfit(h_xs, h_ys, 1)  # [slope, intercept]
        # Vertical arm: fit x as function of y
        v_coeffs = np.polyfit(v_ys, v_xs, 1)  # [slope, intercept]

        # Intersection: y = a1*x + b1 and x = a2*y + b2
        # Substitute: y = a1*(a2*y + b2) + b1
        # y = a1*a2*y + a1*b2 + b1
        # y(1 - a1*a2) = a1*b2 + b1
        a1, b1 = h_coeffs
        a2, b2 = v_coeffs

        denom = 1 - a1 * a2
        if abs(denom) < 1e-10:
            return cx, cy, h_coeffs, v_coeffs

        int_y = (a1 * b2 + b1) / denom
        int_x = a2 * int_y + b2

        return int_x, int_y, h_coeffs, v_coeffs
    except Exception:
        return cx, cy, None, None


def show_cross_detail(gray, binary, labels, stats, centroids, cross_row, cross_col,
                      result, dpi, window_size=80):
    """Show detailed view of a single cross with both centroid methods."""
    # Find the cross at (row, col)
    target_cross = None
    for key, (mx, my) in result.measured.items():
        if key == (cross_row, cross_col):
            target_cross = key
            break

    if target_cross is None:
        print(f"Cross ({cross_row}, {cross_col}) not found in results")
        return

    # Find the pixel position from the analysis
    scale = 25.4 / dpi
    # We need the original pixel position — find the nearest blob centroid
    all_crosses = []
    for key in result.measured:
        mx, my = result.measured[key]
        # Convert back to approximate pixel position
        # This is rough — the measured positions are in mm after centering
        all_crosses.append((key, mx, my))

    # Find blob closest to expected position
    nom_x, nom_y = result.nominal[target_cross]
    meas_x, meas_y = result.measured[target_cross]

    # Find the blob centroid closest to this cross
    best_blob = None
    best_dist = float('inf')
    for i in range(1, len(centroids)):
        cx_px, cy_px = centroids[i]
        # Convert blob centroid to mm for comparison
        # (rough — just for finding the right blob)
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 50:
            continue
        if best_blob is None:
            best_blob = i
        # Use position relative to image center
        img_cx = gray.shape[1] / 2
        img_cy = gray.shape[0] / 2
        blob_mm_x = (cx_px - img_cx) * scale
        blob_mm_y = -(cy_px - img_cy) * scale  # flip Y
        dist = (blob_mm_x - meas_x)**2 + (blob_mm_y - meas_y)**2
        if dist < best_dist:
            best_dist = dist
            best_blob = i

    if best_blob is None:
        print("Could not find corresponding blob")
        return

    # Get blob info
    blob_cx, blob_cy = centroids[best_blob]
    blob_x = stats[best_blob, cv2.CC_STAT_LEFT]
    blob_y = stats[best_blob, cv2.CC_STAT_TOP]
    blob_w = stats[best_blob, cv2.CC_STAT_WIDTH]
    blob_h = stats[best_blob, cv2.CC_STAT_HEIGHT]
    blob_area = stats[best_blob, cv2.CC_STAT_AREA]

    # Extract crop around the cross
    pad = window_size
    y0 = max(0, int(blob_cy) - pad)
    y1 = min(gray.shape[0], int(blob_cy) + pad)
    x0 = max(0, int(blob_cx) - pad)
    x1 = min(gray.shape[1], int(blob_cx) + pad)

    gray_crop = gray[y0:y1, x0:x1]
    binary_crop = binary[y0:y1, x0:x1]

    # Brightness-weighted centroid (what we use now)
    signal_crop = gray_crop.copy().astype(np.float64)
    if gray_crop.mean() > 128:  # dark on light
        signal_crop = 255.0 - signal_crop
    bw_cy, bw_cx = ndimage.center_of_mass(signal_crop * (binary_crop > 0))

    # Line intersection centroid
    li_cx, li_cy, h_coeffs, v_coeffs = compute_line_intersection(binary_crop)

    # Difference
    diff_px = np.sqrt((bw_cx - li_cx)**2 + (bw_cy - li_cy)**2)
    diff_mm = diff_px * scale

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1e1e1e')

    # 1. Grayscale with centroids
    ax1 = axes[0]
    ax1.imshow(gray_crop, cmap='gray', interpolation='nearest')
    ax1.plot(bw_cx, bw_cy, 'r+', markersize=15, markeredgewidth=2, label='Brightness centroid')
    ax1.plot(li_cx, li_cy, 'gx', markersize=15, markeredgewidth=2, label='Line intersection')
    ax1.set_title(f'Cross ({cross_row},{cross_col}) - Grayscale\n'
                  f'Red=brightness, Green=geometric\n'
                  f'Diff: {diff_px:.2f}px = {diff_mm:.4f}mm',
                  color='white', fontsize=10)
    ax1.legend(fontsize=8, loc='upper right')
    ax1.set_facecolor('#1e1e1e')
    ax1.tick_params(colors='gray')

    # 2. Binary with blob outline and fitted lines
    ax2 = axes[1]
    ax2.imshow(binary_crop, cmap='gray', interpolation='nearest')
    ax2.plot(bw_cx, bw_cy, 'r+', markersize=15, markeredgewidth=2)
    ax2.plot(li_cx, li_cy, 'gx', markersize=15, markeredgewidth=2)

    # Draw fitted lines
    if h_coeffs is not None:
        xs = np.linspace(0, binary_crop.shape[1], 100)
        ys = h_coeffs[0] * xs + h_coeffs[1]
        ax2.plot(xs, ys, 'c-', linewidth=1, alpha=0.7, label='H-arm fit')
    if v_coeffs is not None:
        ys = np.linspace(0, binary_crop.shape[0], 100)
        xs = v_coeffs[0] * ys + v_coeffs[1]
        ax2.plot(xs, ys, 'm-', linewidth=1, alpha=0.7, label='V-arm fit')

    ax2.set_title(f'Binary with fitted lines\n'
                  f'Blob: {blob_w}x{blob_h}px, area={blob_area}px\n'
                  f'Aspect: {max(blob_w,blob_h)/max(min(blob_w,blob_h),1):.2f}',
                  color='white', fontsize=10)
    ax2.legend(fontsize=8, loc='upper right')
    ax2.set_facecolor('#1e1e1e')
    ax2.tick_params(colors='gray')

    # 3. Brightness heatmap
    ax3 = axes[2]
    im = ax3.imshow(signal_crop * (binary_crop > 0), cmap='hot', interpolation='nearest')
    ax3.plot(bw_cx, bw_cy, 'w+', markersize=15, markeredgewidth=2)
    ax3.set_title(f'Brightness (drives centroid)\n'
                  f'Brighter regions pull centroid',
                  color='white', fontsize=10)
    ax3.set_facecolor('#1e1e1e')
    ax3.tick_params(colors='gray')
    plt.colorbar(im, ax=ax3, fraction=0.046)

    fig.suptitle(f'Cross ({cross_row},{cross_col}) — Centroid Analysis\n'
                 f'Nominal: ({nom_x:.2f}, {nom_y:.2f})mm  '
                 f'Measured: ({meas_x:.2f}, {meas_y:.2f})mm  '
                 f'Error: {np.sqrt((nom_x-meas_x)**2+(nom_y-meas_y)**2):.4f}mm',
                 color='white', fontsize=11)

    plt.tight_layout()
    plt.show()


def show_grid_overview(result, gray, binary, labels, stats, centroids, dpi):
    """Show overview of all crosses with centroid comparison."""
    scale = 25.4 / dpi
    h, w = gray.shape

    fig, ax = plt.subplots(1, 1, figsize=(14, 10), facecolor='#1e1e1e')
    ax.set_facecolor('#1e1e1e')

    # Plot nominal vs measured
    for key in result.nominal:
        nx, ny = result.nominal[key]
        ax.plot(nx, ny, 'g+', markersize=6, markeredgewidth=0.5, alpha=0.4)

    for key in result.measured:
        mx, my = result.measured[key]
        ax.plot(mx, my, 'r.', markersize=3)
        if key in result.nominal:
            nx, ny = result.nominal[key]
            dev = np.sqrt((nx-mx)**2 + (ny-my)**2)
            # Color by deviation: green=good, yellow=ok, red=bad
            color = '#00ff00' if dev < 0.1 else '#ffff00' if dev < 0.3 else '#ff0000'
            ax.annotate('', xy=(mx, my), xytext=(nx, ny),
                       arrowprops=dict(arrowstyle='->', color=color, lw=0.8))

    ax.set_xlabel('X (mm)', color='gray')
    ax.set_ylabel('Y (mm)', color='gray')
    ax.set_title(f'Distortion Map — {len(result.measured)} crosses\n'
                 f'Avg: {result.avg_deviation:.4f}mm  Max: {result.max_deviation:.4f}mm\n'
                 f'Green=<0.1mm  Yellow=0.1-0.3mm  Red=>0.3mm',
                 color='white', fontsize=11)
    ax.set_aspect('equal')
    ax.grid(True, color='#333333', linewidth=0.5)
    ax.tick_params(colors='gray')

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Cross Detection Debug Tool")
    parser.add_argument("image", help="Scan image path")
    parser.add_argument("--grid", default="23x21", help="Grid size (cols x rows)")
    parser.add_argument("--step-size", type=float, default=7.69516, help="Step size in mm")
    parser.add_argument("--cross", help="Specific cross to inspect (row,col), e.g. '10,5'")
    parser.add_argument("--overview", action="store_true", help="Show grid overview only")
    args = parser.parse_args()

    ncols, nrows = map(int, args.grid.split('x'))

    print(f"Loading and analyzing {args.image}...")
    result, gray, binary, labels, stats, centroids, dpi = \
        detect_cross_centers_debug(args.image, ncols, nrows, args.step_size)

    print(f"  Detected: {len(result.measured)} / {ncols * nrows}")
    print(f"  Avg dev: {result.avg_deviation:.4f} mm")
    print(f"  Max dev: {result.max_deviation:.4f} mm")

    if args.overview or not args.cross:
        show_grid_overview(result, gray, binary, labels, stats, centroids, dpi)

    if args.cross:
        r, c = map(int, args.cross.split(','))
        show_cross_detail(gray, binary, labels, stats, centroids, r, c, result, dpi)
    elif not args.overview:
        # Show the worst cross
        worst_key = None
        worst_dev = 0
        for key in result.nominal:
            if key in result.measured:
                nx, ny = result.nominal[key]
                mx, my = result.measured[key]
                dev = np.sqrt((nx-mx)**2 + (ny-my)**2)
                if dev > worst_dev:
                    worst_dev = dev
                    worst_key = key

        if worst_key:
            print(f"\n  Showing worst cross: ({worst_key[0]},{worst_key[1]}) — {worst_dev:.4f}mm")
            show_cross_detail(gray, binary, labels, stats, centroids,
                            worst_key[0], worst_key[1], result, dpi)


if __name__ == "__main__":
    main()
