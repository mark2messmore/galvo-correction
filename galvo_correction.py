#!/usr/bin/env python3
"""Galvo Distortion Correction Tool for NRG LightSync.

Processes scanned images of burned calibration crosses and outputs a
tab-separated coordinates file that LightSync's "Import Coordinates"
consumes directly.

Usage:
    python galvo_correction.py scan.jpg --grid 13x11
    python galvo_correction.py scan.jpg --grid 15x15 --dpi 600 -o coords.txt
    python galvo_correction.py --gui
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # allow large scanner images (500M+ pixels)
from scipy import ndimage
from scipy.stats import linregress


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CrossDetection:
    """Detected cross centroid."""
    y_px: float
    x_px: float
    strength: float  # total signal in neighborhood (for orientation marker)
    row: int = -1
    col: int = -1


@dataclass
class GridInfo:
    """Detected grid parameters."""
    nrows: int
    ncols: int
    pitch_mm: float
    rotation_deg: float
    orientation_corner: str = ""  # "TL", "TR", "BL", "BR" in image coords


@dataclass
class AnalysisResult:
    """Full analysis result."""
    crosses: list[CrossDetection]
    grid: GridInfo
    nominal: dict[tuple[int, int], tuple[float, float]]
    measured: dict[tuple[int, int], tuple[float, float]]
    dpi: float
    image_path: str
    gray: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def avg_deviation(self) -> float:
        devs = self._deviations()
        return float(np.mean(devs)) if devs else 0.0

    @property
    def max_deviation(self) -> float:
        devs = self._deviations()
        return float(np.max(devs)) if devs else 0.0

    def _deviations(self) -> list[float]:
        devs = []
        for key in self.nominal:
            if key in self.measured:
                nx, ny = self.nominal[key]
                mx, my = self.measured[key]
                devs.append(np.sqrt((nx - mx) ** 2 + (ny - my) ** 2))
        return devs


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_image(path: str, max_dpi: float = 600.0) -> tuple[np.ndarray, float]:
    """Load image, convert to grayscale, extract DPI.

    Images above *max_dpi* are automatically downsampled — 600 DPI already
    gives ~2 micron centroid accuracy, so higher resolutions just waste RAM.
    """
    img = Image.open(path)
    dpi_info = img.info.get("dpi")
    if isinstance(dpi_info, tuple):
        dpi = float(dpi_info[0])
    elif dpi_info is not None:
        dpi = float(dpi_info)
    else:
        dpi = 300.0  # fallback

    if dpi > max_dpi:
        scale = max_dpi / dpi
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        dpi = max_dpi

    gray = np.array(img.convert("L"), dtype=np.float64)
    return gray, dpi


# ---------------------------------------------------------------------------
# Polarity detection
# ---------------------------------------------------------------------------

def detect_polarity(gray: np.ndarray) -> bool:
    """Return True if crosses are bright on dark background (white-on-black)."""
    hist, _ = np.histogram(gray.astype(np.uint8), bins=256, range=(0, 256))
    peak = int(np.argmax(hist))
    return peak < 128


# ---------------------------------------------------------------------------
# Paper mask (exclude scanner bed edges)
# ---------------------------------------------------------------------------

def detect_paper_mask(gray: np.ndarray) -> np.ndarray | None:
    """Detect the dark paper region to exclude bright scanner bed edges.

    Returns a binary mask (1 = paper) or None if no masking is needed.
    """
    h, w = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    border_mean = float(np.mean(border))
    center_mean = float(np.mean(center))

    if abs(border_mean - center_mean) < 50:
        return None  # no scanner bed visible

    thresh = (border_mean + center_mean) / 2
    if border_mean > center_mean:
        paper_raw = (gray < thresh).astype(np.uint8)
    else:
        paper_raw = (gray > thresh).astype(np.uint8)

    paper_raw = ndimage.binary_closing(
        paper_raw, structure=np.ones((21, 21)),
    ).astype(np.uint8)
    labeled, n = ndimage.label(paper_raw)
    if n == 0:
        return None
    sizes = ndimage.sum(paper_raw, labeled, range(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    mask = (labeled == largest).astype(np.uint8)
    mask = ndimage.binary_dilation(mask, structure=np.ones((11, 11))).astype(np.uint8)
    return mask


# ---------------------------------------------------------------------------
# Cross detection via OpenCV connected components
# ---------------------------------------------------------------------------

def find_crosses(
    gray: np.ndarray,
    ncols: int,
    nrows: int,
    dpi: float,
    **_kwargs,
) -> list[CrossDetection]:
    """Find cross centers using threshold + connectedComponents + grid sort.

    Simple and robust:
    1. Otsu threshold → binary image
    2. connectedComponentsWithStats → blob centroids
    3. Filter by median area (self-calibrating)
    4. Sort into grid rows by Y-gap, columns by X
    5. Sub-pixel refinement via center-of-mass
    """
    expected = ncols * nrows
    h, w = gray.shape

    # Convert to uint8 if needed
    if gray.dtype != np.uint8:
        img8 = (gray / gray.max() * 255).astype(np.uint8) if gray.max() > 0 else gray.astype(np.uint8)
    else:
        img8 = gray

    # Detect polarity: dark crosses on light background or vice versa
    white_on_black = detect_polarity(gray)
    if not white_on_black:
        img8 = cv2.bitwise_not(img8)

    # Otsu threshold — automatic, no tuning
    _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Connected components with stats
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )

    if num_labels < 2:
        return []

    # Filter by area: skip label 0 (background), keep blobs near median size
    areas = stats[1:, cv2.CC_STAT_AREA]
    median_area = float(np.median(areas))

    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 0.15 * median_area < area < 5.0 * median_area:
            cx, cy = centroids[i]
            candidates.append((cx, cy, float(area)))

    if len(candidates) < expected:
        # Try adaptive threshold as fallback
        binary2 = cv2.adaptiveThreshold(
            img8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 51, -5
        )
        num2, labels2, stats2, centroids2 = cv2.connectedComponentsWithStats(
            binary2, connectivity=8, ltype=cv2.CV_32S
        )
        if num2 > num_labels:
            areas2 = stats2[1:, cv2.CC_STAT_AREA]
            median_area2 = float(np.median(areas2))
            candidates2 = []
            for i in range(1, num2):
                area = stats2[i, cv2.CC_STAT_AREA]
                if 0.15 * median_area2 < area < 5.0 * median_area2:
                    cx, cy = centroids2[i]
                    candidates2.append((cx, cy, float(area)))
            if len(candidates2) > len(candidates):
                candidates = candidates2

    # Sort candidates by area (closest to median first) and take top `expected`
    candidates.sort(key=lambda c: abs(c[2] - median_area))
    if len(candidates) > expected:
        candidates = candidates[:expected]

    # Sub-pixel refinement via line intersection (geometric center of cross arms)
    # This is immune to brightness asymmetry — it finds where the arms intersect.
    pitch_px = max(10, dpi * 5.0 / 25.4)
    refine_r = max(8, int(pitch_px * 0.15))

    crosses: list[CrossDetection] = []
    for cx, cy, area in candidates:
        cy_int, cx_int = int(round(cy)), int(round(cx))
        y0 = max(0, cy_int - refine_r)
        y1 = min(h, cy_int + refine_r + 1)
        x0 = max(0, cx_int - refine_r)
        x1 = min(w, cx_int + refine_r + 1)
        binary_crop = binary[y0:y1, x0:x1]

        # Find geometric intersection of cross arms
        refined_x, refined_y = _line_intersection_centroid(binary_crop)

        if refined_x is not None:
            crosses.append(CrossDetection(
                y_px=y0 + refined_y,
                x_px=x0 + refined_x,
                strength=area,
            ))
        else:
            # Fallback to blob centroid
            crosses.append(CrossDetection(
                y_px=cy, x_px=cx, strength=area,
            ))

    return crosses


def _line_intersection_centroid(binary_crop):
    """Find the geometric center of a cross by fitting lines to each arm
    and computing their intersection. Immune to brightness asymmetry.

    Returns (x, y) in crop coordinates, or (None, None) on failure.
    """
    h, w = binary_crop.shape
    cy, cx = h / 2.0, w / 2.0

    ys, xs = np.where(binary_crop > 0)
    if len(xs) < 10:
        return None, None

    # Separate horizontal arm pixels (near vertical center)
    band_h = max(3, int(h * 0.25))
    h_mask = np.abs(ys - cy) < band_h
    h_xs, h_ys = xs[h_mask], ys[h_mask]

    # Separate vertical arm pixels (near horizontal center)
    band_w = max(3, int(w * 0.25))
    v_mask = np.abs(xs - cx) < band_w
    v_xs, v_ys = xs[v_mask], ys[v_mask]

    if len(h_xs) < 5 or len(v_xs) < 5:
        return None, None

    try:
        # Fit lines: horizontal arm y=a1*x+b1, vertical arm x=a2*y+b2
        h_coeffs = np.polyfit(h_xs.astype(np.float64), h_ys.astype(np.float64), 1)
        v_coeffs = np.polyfit(v_ys.astype(np.float64), v_xs.astype(np.float64), 1)

        a1, b1 = h_coeffs  # y = a1*x + b1
        a2, b2 = v_coeffs  # x = a2*y + b2

        # Solve intersection: y = a1*x + b1 and x = a2*y + b2
        # y = a1*(a2*y + b2) + b1 → y(1 - a1*a2) = a1*b2 + b1
        denom = 1.0 - a1 * a2
        if abs(denom) < 1e-10:
            return None, None

        int_y = (a1 * b2 + b1) / denom
        int_x = a2 * int_y + b2

        # Sanity check: intersection should be within the crop
        if 0 <= int_x < w and 0 <= int_y < h:
            return float(int_x), float(int_y)
        else:
            return None, None
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# 1-D clustering
# ---------------------------------------------------------------------------

def cluster_1d(
    values: np.ndarray,
    n_expected: int | None = None,
    min_cluster_size: int = 3,
) -> list[np.ndarray]:
    """Cluster 1-D values into groups.

    If *n_expected* is given, split at exactly the (n_expected - 1) largest
    gaps — deterministic and robust.  Otherwise, auto-detect via the biggest
    jump in sorted diffs (original heuristic).
    """
    if len(values) == 0:
        return []
    order = np.argsort(values)
    sorted_v = values[order]
    diffs = np.diff(sorted_v)
    if len(diffs) == 0:
        return [order]

    if n_expected is not None and n_expected > 1 and n_expected - 1 <= len(diffs):
        # Deterministic: find the n_expected-1 largest gaps
        gap_positions = np.argsort(diffs)[::-1][: n_expected - 1]
        gap_positions = np.sort(gap_positions)
        clusters: list[np.ndarray] = []
        start = 0
        for gp in gap_positions:
            clusters.append(order[start : gp + 1])
            start = gp + 1
        clusters.append(order[start:])
        return clusters

    # Auto-detect: biggest jump in sorted diffs
    sorted_diffs = np.sort(diffs)
    jumps = np.diff(sorted_diffs)
    break_idx = int(np.argmax(jumps))
    threshold = (sorted_diffs[break_idx] + sorted_diffs[break_idx + 1]) / 2

    cluster_lists: list[list[int]] = [[int(order[0])]]
    for i in range(1, len(order)):
        if diffs[i - 1] > threshold:
            cluster_lists.append([])
        cluster_lists[-1].append(int(order[i]))

    cluster_lists = [c for c in cluster_lists if len(c) >= min_cluster_size]
    return [np.array(c) for c in cluster_lists]


# ---------------------------------------------------------------------------
# Grid detection & assignment
# ---------------------------------------------------------------------------

def detect_grid(
    crosses: list[CrossDetection], dpi: float, ncols: int, nrows: int,
) -> GridInfo:
    """Compute pitch and rotation from detected cross positions."""
    scale = 25.4 / dpi
    ys = np.array([c.y_px for c in crosses])
    xs = np.array([c.x_px for c in crosses])

    row_clusters = cluster_1d(ys, n_expected=nrows)
    col_clusters = cluster_1d(xs, n_expected=ncols)

    row_centers = sorted(float(np.mean(ys[c])) for c in row_clusters)
    col_centers = sorted(float(np.mean(xs[c])) for c in col_clusters)

    row_spacings = np.diff(row_centers) * scale
    col_spacings = np.diff(col_centers) * scale
    pitch_y = float(np.median(row_spacings)) if len(row_spacings) else 0.0
    pitch_x = float(np.median(col_spacings)) if len(col_spacings) else 0.0
    pitch_mm = (pitch_x + pitch_y) / 2 if (pitch_x and pitch_y) else max(pitch_x, pitch_y)

    rotation_deg = 0.0
    if len(row_clusters) >= 2:
        longest = max(row_clusters, key=len)
        if len(longest) > 2:
            rx, ry = xs[longest], ys[longest]
            si = np.argsort(rx)
            slope, _, _, _, _ = linregress(rx[si], ry[si])
            rotation_deg = float(np.degrees(np.arctan(slope)))

    return GridInfo(
        nrows=nrows,
        ncols=ncols,
        pitch_mm=round(pitch_mm, 5),
        rotation_deg=round(rotation_deg, 4),
    )


def assign_grid_positions(
    crosses: list[CrossDetection], grid: GridInfo,
) -> tuple[list[CrossDetection], list[str]]:
    """Assign (row, col) to each cross based on nearest cluster center.

    Returns (deduplicated_crosses, warnings).  When multiple peaks map to
    the same grid cell, only the strongest is kept.
    """
    # Sort all crosses by Y (top to bottom in image)
    sorted_by_y = sorted(crosses, key=lambda c: c.y_px)

    # Split into rows: we expect nrows rows of ncols each
    # Use Y-gaps to find row boundaries
    ys = np.array([c.y_px for c in sorted_by_y])
    gaps = np.diff(ys)

    # Find row boundaries using gap analysis
    # True row gaps should be much larger than within-row Y-variation
    # Sort gaps descending, the top (nrows-1) should cluster together
    if len(gaps) >= grid.nrows - 1:
        sorted_gaps = np.sort(gaps)[::-1]
        # The (nrows-1)th largest gap is the smallest "real" row gap
        # Use 70% of that as the threshold to be safe
        min_row_gap = sorted_gaps[grid.nrows - 2] * 0.7 if grid.nrows >= 2 else 0

        # Split at gaps above threshold
        gap_indices = [i for i, g in enumerate(gaps) if g >= min_row_gap]

        if len(gap_indices) == grid.nrows - 1:
            # Perfect split
            gap_indices = np.sort(gap_indices)
            rows = []
            start = 0
            for gi in gap_indices:
                rows.append(sorted_by_y[start:gi + 1])
                start = gi + 1
            rows.append(sorted_by_y[start:])
        else:
            # Threshold didn't give exact nrows-1 splits, fall back to top-N gaps
            gap_indices = np.argsort(gaps)[::-1][:grid.nrows - 1]
            gap_indices = np.sort(gap_indices)
            rows = []
            start = 0
            for gi in gap_indices:
                rows.append(sorted_by_y[start:gi + 1])
                start = gi + 1
            rows.append(sorted_by_y[start:])

        # Validate: merge any row that's too small with its neighbor
        target_cols = grid.ncols
        merged = True
        while merged:
            merged = False
            for i in range(len(rows)):
                if len(rows[i]) < target_cols:
                    # This row is short — merge with whichever neighbor
                    # makes the combined count closest to target
                    best_j = None
                    best_diff = 9999
                    for j in [i - 1, i + 1]:
                        if 0 <= j < len(rows):
                            combined = len(rows[i]) + len(rows[j])
                            diff = abs(combined - target_cols)
                            if diff < best_diff:
                                best_diff = diff
                                best_j = j
                    if best_j is not None and best_diff <= 2:
                        lo, hi = min(i, best_j), max(i, best_j)
                        rows[lo] = rows[lo] + rows[hi]
                        rows.pop(hi)
                        merged = True
                        break
    else:
        chunk = max(1, len(sorted_by_y) // grid.nrows)
        rows = [sorted_by_y[i:i + chunk] for i in range(0, len(sorted_by_y), chunk)]

    # Assign row/col: sort each row by X (left to right)
    for r_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda c: c.x_px)
        for c_idx, cross in enumerate(row_sorted):
            cross.row = r_idx
            cross.col = c_idx

    # De-duplicate: keep strongest peak per grid cell
    seen: dict[tuple[int, int], CrossDetection] = {}
    for cross in crosses:
        key = (cross.row, cross.col)
        if key in seen:
            if cross.strength > seen[key].strength:
                seen[key] = cross
        else:
            seen[key] = cross

    warnings: list[str] = []
    expected = grid.nrows * grid.ncols
    found = len(seen)
    if found < expected:
        missing = [
            (r, c)
            for r in range(grid.nrows)
            for c in range(grid.ncols)
            if (r, c) not in seen
        ]
        if missing:
            warnings.append(f"Missing {len(missing)} crosses: {missing[:10]}")
    if found < 0.9 * expected:
        warnings.append(f"Only {found}/{expected} crosses detected ({100 * found / expected:.0f}%)")

    return list(seen.values()), warnings


# ---------------------------------------------------------------------------
# Orientation marker
# ---------------------------------------------------------------------------

def find_orientation_marker(
    crosses: list[CrossDetection], grid: GridInfo,
    gray: np.ndarray | None = None,
) -> str:
    """Identify the orientation marker (the non-square corner cross).

    The marker corner has an extended arm, making it taller or wider than
    normal crosses. We detect it by finding the corner blob with the
    highest aspect ratio (most non-square).
    Returns "TL", "TR", "BL", or "BR" in image coords.
    """
    corner_keys = {
        "TL": (0, 0),
        "TR": (0, grid.ncols - 1),
        "BL": (grid.nrows - 1, 0),
        "BR": (grid.nrows - 1, grid.ncols - 1),
    }
    corners: dict[str, CrossDetection] = {}
    for cross in crosses:
        for label, (r, c) in corner_keys.items():
            if cross.row == r and cross.col == c:
                corners[label] = cross

    if not corners:
        return "TL"

    # If we have the grayscale image, use blob shape to detect the long cross
    if gray is not None:
        try:
            img8 = gray.astype(np.uint8) if gray.dtype == np.uint8 else \
                   (gray / gray.max() * 255).astype(np.uint8) if gray.max() > 0 else \
                   gray.astype(np.uint8)
            if not detect_polarity(gray):
                img8 = cv2.bitwise_not(img8)
            _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8, ltype=cv2.CV_32S
            )

            # For each corner cross, find the nearest blob and check its aspect ratio
            best_label = "TL"
            best_aspect = 0.0
            for label_name, cross in corners.items():
                # Find blob closest to this corner's pixel position
                best_dist = float('inf')
                best_blob_aspect = 1.0
                for i in range(1, num_labels):
                    cx, cy = centroids[i]
                    dist = (cx - cross.x_px)**2 + (cy - cross.y_px)**2
                    if dist < best_dist:
                        best_dist = dist
                        bw = stats[i, cv2.CC_STAT_WIDTH]
                        bh = stats[i, cv2.CC_STAT_HEIGHT]
                        best_blob_aspect = max(bw, bh) / max(min(bw, bh), 1)

                if best_blob_aspect > best_aspect:
                    best_aspect = best_blob_aspect
                    best_label = label_name

            if best_aspect > 1.3:  # clearly non-square
                return best_label
        except Exception:
            pass  # fall through to strength-based detection

    # Fallback: find the outlier by strength
    strengths = [corners[k].strength for k in corners]
    median_s = float(np.median(strengths))
    return max(corners, key=lambda k: abs(corners[k].strength - median_s))


# ---------------------------------------------------------------------------
# Coordinate computation
# ---------------------------------------------------------------------------

def compute_coordinates(
    crosses: list[CrossDetection],
    grid: GridInfo,
    dpi: float,
) -> tuple[dict[tuple[int, int], tuple[float, float]],
           dict[tuple[int, int], tuple[float, float]]]:
    """Convert pixel centroids to mm coordinates.

    Returns (nominal_positions, measured_positions) both centered at origin.
    Row 0 = most-negative Y (bottom), Col 0 = most-negative X (left).
    """
    scale = 25.4 / dpi

    # Convert to mm, center, flip Y (image Y-down → laser Y-up)
    pos_mm: dict[tuple[int, int], tuple[float, float]] = {}
    for cross in crosses:
        pos_mm[(cross.row, cross.col)] = (cross.x_px * scale, cross.y_px * scale)

    all_x = np.array([p[0] for p in pos_mm.values()])
    all_y = np.array([p[1] for p in pos_mm.values()])
    cx, cy = float(np.mean(all_x)), float(np.mean(all_y))

    centered: dict[tuple[int, int], tuple[float, float]] = {}
    for key, (x, y) in pos_mm.items():
        centered[key] = (x - cx, -(y - cy))

    # Re-index so row 0 = most-negative Y, col 0 = most-negative X
    row_y: dict[int, list[float]] = {}
    col_x: dict[int, list[float]] = {}
    for (r, c), (x, y) in centered.items():
        row_y.setdefault(r, []).append(y)
        col_x.setdefault(c, []).append(x)

    row_order = sorted(row_y, key=lambda r: float(np.mean(row_y[r])))
    col_order = sorted(col_x, key=lambda c: float(np.mean(col_x[c])))
    row_map = {old: new for new, old in enumerate(row_order)}
    col_map = {old: new for new, old in enumerate(col_order)}

    measured: dict[tuple[int, int], tuple[float, float]] = {}
    for (r, c), pos in centered.items():
        measured[(row_map[r], col_map[c])] = pos

    # Re-center on the center cross
    center_r = grid.nrows // 2
    center_c = grid.ncols // 2
    if (center_r, center_c) in measured:
        off_x, off_y = measured[(center_r, center_c)]
        measured = {k: (x - off_x, y - off_y) for k, (x, y) in measured.items()}

    # Nominal positions: perfect grid centered at origin
    nominal: dict[tuple[int, int], tuple[float, float]] = {}
    half_x = (grid.ncols - 1) * grid.pitch_mm / 2
    half_y = (grid.nrows - 1) * grid.pitch_mm / 2
    for r in range(grid.nrows):
        for c in range(grid.ncols):
            nominal[(r, c)] = (
                round(-half_x + c * grid.pitch_mm, 5),
                round(-half_y + r * grid.pitch_mm, 5),
            )

    return nominal, measured


# ---------------------------------------------------------------------------
# Coordinate file writer
# ---------------------------------------------------------------------------

def write_coordinates(
    nominal: dict[tuple[int, int], tuple[float, float]],
    measured: dict[tuple[int, int], tuple[float, float]],
    output_path: str,
) -> int:
    """Write LightSync-compatible tab-separated coordinates file."""
    with open(output_path, "w") as f:
        f.write("// original x\toriginal y\treal x\treal y\n")
        count = 0
        for key in sorted(nominal.keys()):
            if key in measured:
                nx, ny = nominal[key]
                mx, my = measured[key]
                f.write(f"{nx:.5f}\t{ny:.5f}\t{mx:.5f}\t{my:.5f}\n")
                count += 1
    return count


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------

def analyze_image(
    image_path: str,
    ncols: int = 13,
    nrows: int = 11,
    dpi_override: float | None = None,
    step_size: float | None = None,
) -> AnalysisResult:
    """Run the full detection pipeline on a scan image."""
    expected = ncols * nrows

    # 1. Load
    gray, dpi = load_image(image_path)
    if dpi_override:
        dpi = dpi_override

    # 2. Find crosses — threshold + connected components (simple, robust)
    crosses = find_crosses(gray, ncols, nrows, dpi)

    if len(crosses) < 4:
        return AnalysisResult(
            crosses=crosses,
            grid=GridInfo(nrows, ncols, 0, 0),
            nominal={},
            measured={},
            dpi=dpi,
            image_path=image_path,
            gray=gray,
            warnings=[f"Only {len(crosses)} peaks found — expected {expected}"],
        )

    # 3. Grid detection (pitch, rotation)
    grid = detect_grid(crosses, dpi, ncols, nrows)

    # 3b. Step size override
    if step_size is not None and grid.pitch_mm > 0:
        dpi = dpi * (grid.pitch_mm / step_size)
        grid.pitch_mm = round(step_size, 5)

    # 4. De-rotate
    warnings: list[str] = []
    if abs(grid.rotation_deg) > 10:
        warnings.append(
            f"Large rotation ({grid.rotation_deg:.1f} deg) — consider re-scanning"
        )
    if abs(grid.rotation_deg) > 0.01:
        center_x = float(np.mean([c.x_px for c in crosses]))
        center_y = float(np.mean([c.y_px for c in crosses]))
        angle = np.radians(-grid.rotation_deg)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        for cross in crosses:
            dx = cross.x_px - center_x
            dy = cross.y_px - center_y
            cross.x_px = center_x + dx * cos_a - dy * sin_a
            cross.y_px = center_y + dx * sin_a + dy * cos_a

    # 5. Assign grid positions (deduplicates — keeps strongest per cell)
    crosses, assign_warnings = assign_grid_positions(crosses, grid)
    warnings.extend(assign_warnings)

    # 6. Orientation marker
    grid.orientation_corner = find_orientation_marker(crosses, grid, gray)

    # 7. Coordinates
    nominal, measured = compute_coordinates(crosses, grid, dpi)

    # 8. Validate
    for key in nominal:
        if key in measured:
            nx, ny = nominal[key]
            mx, my = measured[key]
            dev = np.sqrt((nx - mx) ** 2 + (ny - my) ** 2)
            if grid.pitch_mm > 0 and dev > 0.25 * grid.pitch_mm:
                warnings.append(
                    f"Cross ({key[0]},{key[1]}): deviation {dev:.3f}mm > 25% of pitch"
                )

    if measured:
        spacings = []
        for r in range(grid.nrows):
            for c in range(grid.ncols - 1):
                if (r, c) in measured and (r, c + 1) in measured:
                    x1, y1 = measured[(r, c)]
                    x2, y2 = measured[(r, c + 1)]
                    spacings.append(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        if spacings:
            cv = float(np.std(spacings) / np.mean(spacings))
            if cv > 0.10:
                warnings.append(f"Spacing CV = {cv:.1%} — irregular grid")

    return AnalysisResult(
        crosses=crosses,
        grid=grid,
        nominal=nominal,
        measured=measured,
        dpi=dpi,
        image_path=image_path,
        gray=gray,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cli_main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Galvo distortion correction — scan to LightSync coordinates",
    )
    parser.add_argument("image", nargs="?", help="Path to scan image")
    parser.add_argument(
        "--grid", default="13x11",
        help="Grid size as COLSxROWS (default: 13x11)",
    )
    parser.add_argument("--dpi", type=float, default=None, help="Override image DPI")
    parser.add_argument("-o", "--output", default=None, help="Output coordinates file")
    parser.add_argument(
        "--step-size", type=float, default=None,
        help="Override grid step size (mm)",
    )
    parser.add_argument("--gui", action="store_true", help="Launch GUI")
    args = parser.parse_args()

    # Parse grid
    try:
        parts = args.grid.lower().split("x")
        ncols, nrows = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        print(f"Error: invalid grid format '{args.grid}' — use COLSxROWS (e.g. 13x11)",
              file=sys.stderr)
        sys.exit(1)

    if args.gui or args.image is None:
        gui_main(args.image, ncols, nrows)
        return

    image_path = args.image
    if not Path(image_path).exists():
        print(f"Error: file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Analyzing: {image_path}")
    print(f"  Grid:       {ncols} cols x {nrows} rows = {ncols * nrows} expected")
    result = analyze_image(image_path, ncols, nrows, args.dpi, args.step_size)
    grid = result.grid

    print(f"  DPI:        {result.dpi}")
    print(f"  Pitch:      {grid.pitch_mm:.5f} mm")
    print(f"  Rotation:   {grid.rotation_deg:.4f} deg")
    print(f"  Marker:     {grid.orientation_corner} (image coords)")
    print(f"  Detected:   {len(result.measured)} / {ncols * nrows} crosses")
    print(f"  Avg dev:    {result.avg_deviation:.4f} mm")
    print(f"  Max dev:    {result.max_deviation:.4f} mm")

    for w in result.warnings:
        print(f"  [{w}]")

    if args.output:
        out_path = args.output
    else:
        out_path = str(Path(image_path).with_suffix(".txt"))
    count = write_coordinates(result.nominal, result.measured, out_path)
    print(f"  Output:     {out_path} ({count} crosses)")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def gui_main(
    initial_image: str | None = None,
    initial_cols: int = 13,
    initial_rows: int = 11,
) -> None:
    """Launch the tkinter GUI."""
    import tkinter as tk
    from tkinter import filedialog, ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    state: dict = {"result": None, "image_path": None}

    root = tk.Tk()
    root.title("Galvo Distortion Correction")
    root.geometry("1400x1000")
    root.configure(bg="#2d2d2d")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure(".", background="#2d2d2d", foreground="white",
                     fieldbackground="#3d3d3d")
    style.configure("TFrame", background="#2d2d2d")
    style.configure("TLabel", background="#2d2d2d", foreground="white")
    style.configure("TLabelframe", background="#2d2d2d", foreground="white")
    style.configure("TLabelframe.Label", background="#2d2d2d", foreground="white")
    style.configure("TButton", background="#3d3d3d", foreground="white")
    style.configure("TEntry", fieldbackground="#3d3d3d", foreground="white")

    paned = ttk.PanedWindow(root, orient="horizontal")
    paned.pack(fill="both", expand=True, padx=5, pady=5)

    left_frame = ttk.Frame(paned)
    paned.add(left_frame, weight=7)

    # Right panel with scrollbar
    right_outer = ttk.Frame(paned)
    paned.add(right_outer, weight=3)
    right_canvas = tk.Canvas(right_outer, bg="#2d2d2d", highlightthickness=0)
    right_scrollbar = ttk.Scrollbar(right_outer, orient="vertical", command=right_canvas.yview)
    right_frame = ttk.Frame(right_canvas)
    right_frame.bind("<Configure>", lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
    right_canvas.create_window((0, 0), window=right_frame, anchor="nw")
    right_canvas.configure(yscrollcommand=right_scrollbar.set)
    right_scrollbar.pack(side="right", fill="y")
    right_canvas.pack(side="left", fill="both", expand=True)
    # Mouse wheel scrolling
    def _on_mousewheel(event):
        right_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    right_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    fig = Figure(figsize=(8, 6), facecolor="#1e1e1e")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1e1e1e")
    ax.set_aspect("equal")
    ax.set_title("Load an image to begin", color="white", fontsize=11)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_color("gray")

    canvas = FigureCanvasTkAgg(fig, master=left_frame)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    toolbar = NavigationToolbar2Tk(canvas, left_frame)
    toolbar.update()
    toolbar.pack(fill="x")

    def make_label(parent, text, row, col=0, **kw):
        lbl = ttk.Label(parent, text=text, **kw)
        lbl.grid(row=row, column=col, sticky="w", padx=5, pady=2)
        return lbl

    def make_entry(parent, var, row, col=1, width=12):
        ent = ttk.Entry(parent, textvariable=var, width=width)
        ent.grid(row=row, column=col, sticky="ew", padx=5, pady=2)
        return ent

    # -- File section --
    file_frame = ttk.LabelFrame(right_frame, text="Image")
    file_frame.pack(fill="x", padx=5, pady=5)

    file_var = tk.StringVar(value="(none)")
    make_label(file_frame, "File:", 0)
    ttk.Label(file_frame, textvariable=file_var, wraplength=250).grid(
        row=0, column=1, sticky="ew", padx=5, pady=2,
    )

    def on_load():
        path = filedialog.askopenfilename(
            title="Open scan image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.tif *.tiff *.png *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            state["image_path"] = path
            file_var.set(Path(path).name)
            _, d = load_image(path)
            dpi_var.set(str(int(d)))
            status_var.set("Image loaded — click Analyze")

    ttk.Button(file_frame, text="Load Image...", command=on_load).grid(
        row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew",
    )

    # -- Base CT5 file --
    base_ct5_var = tk.StringVar(value="(none)")
    make_label(file_frame, "Base CT5:", 2)
    ttk.Label(file_frame, textvariable=base_ct5_var, wraplength=250).grid(
        row=2, column=1, sticky="ew", padx=5, pady=2,
    )

    def on_load_base_ct5():
        path = filedialog.askopenfilename(
            title="Load base CT5 correction file",
            filetypes=[
                ("CT5 correction files", "*.ct5"),
                ("All files", "*.*"),
            ],
        )
        if path:
            state["base_ct5_path"] = path
            base_ct5_var.set(Path(path).name)
            status_var.set(f"Base CT5 loaded: {Path(path).name}")

    ttk.Button(file_frame, text="Load Base CT5...", command=on_load_base_ct5).grid(
        row=3, column=0, columnspan=2, padx=5, pady=5, sticky="ew",
    )

    # -- Grid section --
    grid_frame = ttk.LabelFrame(right_frame, text="Grid")
    grid_frame.pack(fill="x", padx=5, pady=5)

    cols_var = tk.StringVar(value=str(initial_cols))
    rows_var = tk.StringVar(value=str(initial_rows))
    dpi_var = tk.StringVar(value="600")
    step_var = tk.StringVar(value="auto")

    make_label(grid_frame, "Columns:", 0)
    make_entry(grid_frame, cols_var, 0)
    make_label(grid_frame, "Rows:", 1)
    make_entry(grid_frame, rows_var, 1)
    make_label(grid_frame, "DPI:", 2)
    make_entry(grid_frame, dpi_var, 2)
    make_label(grid_frame, "Step size (mm):", 3)
    make_entry(grid_frame, step_var, 3)
    bits_mm_var = tk.StringVar(value="3227")
    make_label(grid_frame, "bits/mm:", 4)
    make_entry(grid_frame, bits_mm_var, 4)

    # Expected count display
    expected_var = tk.StringVar(value=f"= {initial_cols * initial_rows} crosses")
    expected_lbl = ttk.Label(grid_frame, textvariable=expected_var)
    expected_lbl.grid(row=5, column=0, columnspan=2, sticky="w", padx=5, pady=2)

    def update_expected(*_):
        try:
            c, r = int(cols_var.get()), int(rows_var.get())
            expected_var.set(f"= {c * r} crosses")
        except ValueError:
            expected_var.set("= ? crosses")

    cols_var.trace_add("write", update_expected)
    rows_var.trace_add("write", update_expected)

    # -- Results section --
    results_frame = ttk.LabelFrame(right_frame, text="Results")
    results_frame.pack(fill="x", padx=5, pady=5)

    pitch_var = tk.StringVar(value="—")
    rotation_var = tk.StringVar(value="—")
    marker_var = tk.StringVar(value="—")
    detected_var = tk.StringVar(value="—")
    avg_dev_var = tk.StringVar(value="—")
    max_dev_var = tk.StringVar(value="—")

    for i, (text, var) in enumerate([
        ("Pitch:", pitch_var), ("Rotation:", rotation_var),
        ("Marker:", marker_var), ("Detected:", detected_var),
        ("Avg deviation:", avg_dev_var), ("Max deviation:", max_dev_var),
    ]):
        make_label(results_frame, text, i)
        ttk.Label(results_frame, textvariable=var).grid(
            row=i, column=1, sticky="w", padx=5, pady=2,
        )

    # -- Warnings --
    warn_frame = ttk.LabelFrame(right_frame, text="Warnings")
    warn_frame.pack(fill="both", expand=True, padx=5, pady=5)

    warn_text = tk.Text(
        warn_frame, height=6, bg="#3d3d3d", fg="#ffcc00",
        font=("Consolas", 9), wrap="word", state="disabled",
    )
    warn_text.pack(fill="both", expand=True, padx=2, pady=2)

    # -- Buttons --
    btn_frame = ttk.Frame(right_frame)
    btn_frame.pack(fill="x", padx=5, pady=5)

    def on_analyze():
        path = state.get("image_path")
        if not path:
            status_var.set("Load an image first")
            return
        try:
            nc = int(cols_var.get())
            nr = int(rows_var.get())
        except ValueError:
            status_var.set("Invalid grid dimensions")
            return

        status_var.set(f"Analyzing — looking for {nc * nr} crosses...")
        root.update_idletasks()

        dpi_val = None
        try:
            dpi_val = float(dpi_var.get())
        except ValueError:
            pass

        step_val = None
        sv = step_var.get().strip().lower()
        if sv and sv != "auto":
            try:
                step_val = float(sv)
            except ValueError:
                pass

        result = analyze_image(path, nc, nr, dpi_val, step_val)
        state["result"] = result
        g = result.grid

        pitch_var.set(f"{g.pitch_mm:.5f} mm")
        rotation_var.set(f"{g.rotation_deg:.4f} deg")
        marker_var.set(g.orientation_corner or "—")
        detected_var.set(f"{len(result.measured)} / {nc * nr}")
        avg_dev_var.set(f"{result.avg_deviation:.4f} mm")
        max_dev_var.set(f"{result.max_deviation:.4f} mm")

        warn_text.configure(state="normal")
        warn_text.delete("1.0", "end")
        for w in result.warnings:
            warn_text.insert("end", w + "\n")
        warn_text.configure(state="disabled")

        draw_preview(result)
        status_var.set(f"Done — {len(result.measured)} / {nc * nr} crosses detected")

    def draw_preview(result: AnalysisResult):
        ax.clear()
        ax.set_facecolor("#1e1e1e")
        ax.set_aspect("equal")
        ax.set_title("Distortion Map", color="white", fontsize=11)
        ax.tick_params(colors="gray")
        for spine in ax.spines.values():
            spine.set_color("gray")
        ax.set_xlabel("X (mm)", color="gray")
        ax.set_ylabel("Y (mm)", color="gray")

        for (r, c), (nx, ny) in result.nominal.items():
            ax.plot(nx, ny, "g+", markersize=8, markeredgewidth=0.8, alpha=0.5)

        for (r, c), (mx, my) in result.measured.items():
            ax.plot(mx, my, "r.", markersize=5)
            if (r, c) in result.nominal:
                nx, ny = result.nominal[(r, c)]
                ax.annotate(
                    "", xy=(mx, my), xytext=(nx, ny),
                    arrowprops=dict(arrowstyle="-", color="#4488ff", lw=0.8),
                )

        ax.grid(True, color="#333333", linewidth=0.5)
        fig.tight_layout()
        canvas.draw()

    def on_generate():
        result = state.get("result")
        if result is None:
            status_var.set("Run analysis first")
            return
        path = filedialog.asksaveasfilename(
            title="Save coordinates file",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            initialfile=Path(result.image_path).stem + "_coords.txt",
        )
        if path:
            count = write_coordinates(result.nominal, result.measured, path)
            status_var.set(f"Saved {count} crosses to {Path(path).name}")

    def on_generate_ct5():
        result = state.get("result")
        if result is None:
            status_var.set("Run analysis first")
            return
        if not result.nominal or not result.measured:
            status_var.set("No calibration data — run analysis first")
            return

        try:
            bpm = int(bits_mm_var.get())
        except ValueError:
            status_var.set("Invalid bits/mm value")
            return

        path = filedialog.asksaveasfilename(
            title="Save CT5 correction file",
            defaultextension=".ct5",
            filetypes=[("CT5 correction files", "*.ct5"), ("All files", "*.*")],
            initialfile=Path(result.image_path).stem + "_correction.ct5",
        )
        if not path:
            return

        status_var.set("Generating CT5 correction file...")
        root.update_idletasks()

        try:
            from ct5_generator import (
                build_corrected_grid, write_ct5, read_ct5, MAX_BITS,
            )

            # Check base file is loaded
            base_ct5 = state.get("base_ct5_path")
            if not base_ct5:
                status_var.set("ERROR: Load a Base CT5 file first (the file that was on the galvo during burn)")
                return

            # Build numpy arrays from result dicts
            nominal_list = []
            measured_list = []
            for key in sorted(result.nominal.keys()):
                if key in result.measured:
                    nominal_list.append(result.nominal[key])
                    measured_list.append(result.measured[key])

            nominal_arr = np.array(nominal_list)
            measured_arr = np.array(measured_list)

            # Load base file
            base_bpm, _, base_x, base_y = read_ct5(base_ct5)
            base_x = base_x.copy()
            base_y = base_y.copy()

            # Apply correXionPro algorithm: C_new = C_orig - K * error
            x_grid, y_grid = build_corrected_grid(
                base_x, base_y, nominal_arr, measured_arr, bpm
            )
            write_ct5(path, x_grid, y_grid, bpm)

            status_var.set(f"CT5 saved: {Path(path).name} ({len(nominal_list)} pts, based on {Path(base_ct5).name})")
        except ImportError:
            status_var.set("Error: ct5_generator.py not found — place it next to galvo_correction.py")
        except Exception as e:
            status_var.set(f"CT5 generation error: {e}")

    ttk.Button(btn_frame, text="Analyze", command=on_analyze).pack(fill="x", pady=2)
    ttk.Button(btn_frame, text="Save Coordinates (.txt)", command=on_generate).pack(
        fill="x", pady=2,
    )
    ttk.Button(btn_frame, text="Generate CT5 Correction File", command=on_generate_ct5).pack(
        fill="x", pady=2,
    )

    status_var = tk.StringVar(value="Ready — load a scan image to begin")
    ttk.Label(root, textvariable=status_var, relief="sunken", anchor="w").pack(
        fill="x", side="bottom", padx=2, pady=2,
    )

    if initial_image and Path(initial_image).exists():
        state["image_path"] = initial_image
        file_var.set(Path(initial_image).name)
        _, d = load_image(initial_image)
        dpi_var.set(str(int(d)))
        status_var.set("Image loaded — click Analyze")

    root.mainloop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli_main()
