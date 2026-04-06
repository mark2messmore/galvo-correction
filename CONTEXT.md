# Galvo Distortion Correction Tool — Full Context for Rust Rewrite

## What This Project Does

This tool processes scanned images of burned calibration crosses from a galvo laser welding system (NRG LightSync v1.10.3.1) and outputs a tab-separated coordinates file that LightSync's "Import Coordinates" feature consumes directly.

**Workflow:** Burn crosses on laser paper → scan at 600+ DPI → feed raw scan into this tool → get coordinates .txt file → import into LightSync → done.

This replaces all manual Paint.NET cleanup AND the LightSync image import step.

## Current State

A Python prototype exists (`galvo_correction.py`, ~1038 lines) that works for Cal 3 (142/143 crosses detected) but is **too slow** (~21 seconds) and the user wants to **rewrite everything in Rust** because:
1. Python is too slow (user wants 1-4 second processing, LightSync does it in ~4 seconds)
2. User hates Python and has never had good luck with it
3. Rust will naturally solve the speed problem

## Requirements

### Functional
- Accept a scanned image (JPEG, TIFF, PNG) of burned calibration crosses
- Accept dynamic grid size (e.g., `--grid 13x11` for 143 crosses, `--grid 15x15` for 225 crosses)
- Auto-detect DPI from JPEG JFIF header (fallback to user override or 300)
- Auto-detect image polarity (white-on-black vs black-on-white crosses)
- Find all cross centers with sub-pixel accuracy (~4 micron at 600 DPI)
- Auto-detect grid pitch, rotation angle, and orientation marker
- Output tab-separated coordinates file matching LightSync format
- Process in **1-4 seconds** (this is the #1 priority)
- Work on any scanner, any DPI, any brightness — no manual threshold tuning

### Two Interfaces
1. **CLI** (priority): `galvo-correction scan.jpg --grid 13x11 -o coords.txt`
2. **GUI** (later): Dark-themed (matching `#2d2d2d` background), with image preview showing detected vs nominal positions, distortion vectors

## Output File Format

LightSync "Import Coordinates" expects this exact format:
```
// original x	original y	real x	real y
-89.51922	-74.59935	-87.29247	-75.30337
0.00000	0.00000	0.00000	0.00000
89.51922	74.59935	87.36401	75.00163
```
- Tab-separated columns
- Units: millimeters
- Centered at (0,0) — the center cross of the grid
- "original" = nominal/ideal position, "real" = measured/actual position
- One row per detected cross
- First line is a comment starting with `//`

## Test Images

### Cal 3 (PRIMARY test image — this one works)
- Path: `C:\Users\User\Desktop\572141-01 Detect Calibration\L1 Calibration 3.jpg`
- Resolution: 6600 x 5100 pixels
- DPI: 600
- Paper size: Letter (8.5" x 11")
- Scanner: 600 DPI scanner
- Grid: 13 columns x 11 rows = 143 crosses
- Pitch: ~14.92 mm (matches LightSync ground truth)
- Polarity: dark crosses on lighter paper (black-on-white)
- Python result: 142/143 detected (missing corner at position (0, 12))

### Cal 4 (SECONDARY — problematic, possibly bad scanner)
- Path: `C:\Users\User\Desktop\572141-01 Detect Calibration\L1 Calibration 4.jpg`
- Resolution: 19200 x 27200 pixels
- DPI: 1600
- Paper size: 12" x 17"
- Scanner: 1600 DPI scanner (different from Cal 3)
- Grid: 13 columns x 11 rows = 143 crosses
- Python result: Only 42-65/143 detected (grid is ~40% of total image area, lots of scanner bed noise)
- User suggested this scanner might be "no good"

## Ground Truth — LightSync Measurements Export

File: `C:\Program Files\NRG LightSync\NRG LightSync 1.10.3.1\Measurements\measurements_2026.03.03 11.23.27.txt`

This is what LightSync measured for the same Cal 3 scan. Format:
```
X	Y	mX	mY	aX	aY	Col	Row	0.00000	0.00000
-89.51922	-74.59935	-87.29247	-75.30337	-89.51922	-74.59935	0	0
```
- X, Y = nominal position (mm)
- mX, mY = measured/real position (mm)
- aX, aY = adjusted position (same as nominal here)
- Col, Row = grid position (0-indexed)
- Grid: 13 cols (0-12) x 11 rows (0-10)
- Pitch: 14.91987 mm (derived from 89.51922 / 6 = 14.91987)
- Total: 143 crosses, all detected
- Center cross at Col=6, Row=5 is (0,0)

Key values from ground truth:
- Pitch = 14.91987 mm
- Grid spans: X from -89.51922 to +89.51922 mm, Y from -74.59935 to +74.59935 mm
- Max distortion: ~3.5mm at corners (e.g., col 0 row 0: nominal (-89.52, -74.60), measured (-87.29, -75.30))

## Sample Import File (What LightSync Accepts)

File: `C:\Users\User\Desktop\Atmus Recipes\Calibration_2026.02.09 8.28.11.txt`

This was a previous successful import. Format matches the output format above:
```
// original x	original y	real x	real y
-69.89 -69.89 -69.0017 -71.1181
```
Note: this file uses SPACE-separated values, not tabs. But the LightSync format spec says tab-separated. Both seem to work. Use tabs to be safe.

This file has a different grid (11x11, pitch 13.978mm) because it was from a different calibration.

## Algorithm — What Works (Port This to Rust)

### Processing Pipeline
```
1. Load image → grayscale
2. Read DPI from JFIF header (or user override)
3. Downsample to 300 DPI (speed vs accuracy sweet spot)
   - At 300 DPI: Cal 3 becomes ~3300x2550 = 8.4M pixels
   - 0.6mm cross ≈ 7px wide at 300 DPI
   - center_of_mass gives ~0.01mm accuracy at 300 DPI
4. Detect polarity (histogram peak < 128 = white-on-black)
5. Create signal image (crosses = high values, invert if needed)
6. Gaussian blur (sigma ≈ 0.5mm in pixels = dpi * 0.5 / 25.4)
7. Find candidate peaks:
   - Threshold at mean + 2*std of blurred image
   - Non-maximum suppression (greedy: pick brightest, suppress nearby, repeat)
   - Min distance between peaks ≈ 5mm in pixels
   - Keep up to 5x expected crosses
8. Estimate grid pitch from nearest-neighbor distance histogram MODE
9. Filter candidates by NN distance (keep only those with NN in 0.5-1.5x pitch)
10. Estimate rotation angle from neighbor directions
11. Find grid center (median of grid-like candidates — those with ≥2 neighbors at ~pitch)
12. Build ideal grid centered at grid center, rotated by detected angle
13. For each ideal grid position, snap to nearest candidate within 0.35x pitch
14. Sub-pixel centroid refinement via center_of_mass on small window of UNBLURRED signal
15. Assign (row, col) to each cross via 1D clustering
16. De-duplicate: keep strongest per grid cell
17. Detect orientation marker (strongest corner cross)
18. Convert pixel coords → mm using DPI (25.4 / dpi mm/pixel)
19. Center coordinates at grid center, flip Y (image Y-down → laser Y-up)
20. Re-center on center cross (nrows//2, ncols//2) so it's at (0,0)
21. Compute nominal positions from grid geometry (perfect grid)
22. Write output file
```

### Key Parameters
- Gaussian blur sigma: `max(3.0, dpi * 0.5 / 25.4)` pixels (~0.5mm)
- NMS min distance: `max(5, int(dpi * 5.0 / 25.4))` pixels (~5mm)
- Peak threshold: mean + 2*std of blurred image
- Grid pitch estimation: histogram mode of nearest-neighbor distances
- Candidate filtering: keep if NN distance is 0.5x to 1.5x pitch
- Grid snap radius: 0.35x pitch
- Centroid refinement window: 0.15x pitch radius
- Grid-like check: ≥2 neighbors within 0.7-1.3x pitch

### Speed Strategy for Rust
At 300 DPI, the image is small enough that everything is fast:
- Gaussian blur (separable, sigma≈6px, kernel≈37 wide): ~200ms in naive Rust, ~50ms with autovectorization
- Peak detection (threshold + NMS): instant (few thousand above-threshold pixels)
- Grid fitting: instant (O(N²) with N≈500 candidates)
- Centroid refinement: instant (143 small windows)
- Image loading + JPEG decode + resize: ~500ms (I/O bound)
- **Total target: < 1 second for Cal 3**

### 1D Clustering Algorithm
Used to assign row/col to crosses:
```
Given N values and n_expected clusters:
1. Sort values
2. Compute diffs between consecutive sorted values
3. Find the (n_expected - 1) largest gaps
4. Split at those gaps
```
This is deterministic and robust.

### Orientation Marker
One corner of the calibration grid has an extended arm (longer cross). This makes that corner cross have higher total signal (strength). Compare the 4 corner crosses and pick the one with highest strength.

### Coordinate Centering
1. Convert all cross pixel positions to mm: `x_mm = x_px * 25.4 / dpi`
2. Compute centroid of all detected crosses → (cx, cy)
3. Center: `x = x_mm - cx`, `y = -(y_mm - cy)` (Y flip: image Y goes down, laser Y goes up)
4. Re-order rows/cols so row 0 = most-negative Y, col 0 = most-negative X
5. Re-center on the center cross (nrows//2, ncols//2) so it becomes exactly (0, 0)
6. Nominal positions: perfect grid with detected pitch, centered at origin

## Rust Implementation Plan

### Dependencies (minimal)
```toml
[package]
name = "galvo-correction"
version = "0.1.0"
edition = "2021"

[dependencies]
image = "0.25"
clap = { version = "4", features = ["derive"] }

[profile.release]
opt-level = 3
lto = true
```

Only 2 dependencies! Gaussian blur, NMS, grid fitting, and centroid refinement are all implemented manually — they're simple algorithms and Rust makes them fast.

### Code Structure
Single `src/main.rs` for simplicity (matching the single-file Python approach). ~500-600 lines estimated.

### Key Functions to Implement

```rust
// Data types
struct CrossDetection { x_px: f64, y_px: f64, strength: f32, row: i32, col: i32 }
struct GridInfo { nrows: usize, ncols: usize, pitch_mm: f64, rotation_deg: f64, orientation_corner: String }
struct AnalysisResult { crosses, grid, nominal, measured, dpi, warnings }

// Image loading
fn read_jpeg_dpi(path: &str) -> Option<f64>  // Parse JFIF APP0 header
fn load_image(path: &str, max_dpi: f64) -> (Vec<f32>, usize, usize, f64)

// Detection
fn detect_polarity(gray: &[f32]) -> bool  // histogram peak < 128?
fn gaussian_blur(data: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32>  // separable
fn find_peaks_nms(data: &[f32], w: usize, h: usize, min_dist: usize, max_peaks: usize) -> Vec<(usize, usize, f32)>

// Grid fitting
fn fit_grid(peaks, ncols, nrows, dpi) -> (pitch_px, angle_deg, center_x, center_y, snapped_crosses)
fn cluster_1d(values: &[f64], n_expected: usize) -> Vec<Vec<usize>>

// Coordinates
fn compute_coordinates(crosses, grid, dpi) -> (BTreeMap nominal, BTreeMap measured)
fn write_coordinates(nominal, measured, path) -> usize

// Pipeline
fn analyze_image(path, ncols, nrows, dpi_override, step_size) -> AnalysisResult

// CLI
fn main()  // clap-based CLI
```

### Gaussian Blur (Separable)
```
1. Build 1D kernel: exp(-x²/(2σ²)) for x in -3σ..3σ, normalize
2. Horizontal pass: convolve each row with kernel (clamp edges)
3. Vertical pass: convolve each column with kernel (clamp edges)
```

### Non-Maximum Suppression
```
1. Compute threshold = mean + 2*std of blurred image
2. Collect all pixels above threshold: Vec<(value, x, y)>
3. Sort descending by value
4. Greedy: for each candidate (brightest first):
   - If no existing peak within min_dist (Euclidean), add it
   - Stop when we have enough peaks (5x expected)
```

### Grid Fitting
```
1. For each peak, find nearest-neighbor distance (brute force O(N²), N≈500)
2. Histogram NN distances, find mode → pitch_px
3. Keep only peaks with NN distance in 0.5-1.5x pitch
4. For remaining peaks, look at angle to neighbors at ~pitch distance
5. Median of near-horizontal angles → grid rotation
6. Grid-like peaks (≥2 neighbors at pitch) → median position = grid center
7. Build ideal grid: for each (row, col), compute ideal position rotated around center
8. Snap each ideal position to nearest real peak within 0.35x pitch
9. Refine centroid: on UNBLURRED signal, compute center_of_mass in small window
```

### Center of Mass (Sub-pixel Centroid)
For a small window of the signal image around a peak:
```
cx = sum(x * pixel_value) / sum(pixel_value)
cy = sum(y * pixel_value) / sum(pixel_value)
```
This gives sub-pixel accuracy proportional to 1/SNR. At 600 DPI with good crosses, ~0.1 pixel = ~4 micron accuracy.

## Known Issues & Gotchas

1. **Scanner bed edges**: Bright white areas around dark paper create false peaks. The grid fitting's snap radius handles this — false peaks are far from any grid position. No paper mask needed if grid fitting is robust.

2. **Cal 4 (1600 DPI scanner)**: Grid occupies only ~40% of image. Many false peaks from margins. Downsampling to 300 DPI helps but may not fully solve it. The user suspects this scanner is problematic.

3. **Missing corner cross**: Cal 3 consistently misses one corner cross at position (0, 12). This might be at the edge of the paper where contrast is poor.

4. **Polarity detection**: Simple histogram peak approach works — if the dominant color is dark (peak < 128), crosses are bright on dark. Otherwise invert.

5. **Large images**: Cal 4 is 522M pixels. Must downsample before processing. The `image` crate can handle loading but will use ~500MB RAM. Consider scaled JPEG decoding if speed is critical for large files.

6. **DPI in JFIF**: Most scanner JPEGs store DPI in the JFIF APP0 marker at fixed byte positions. Parse manually — no need for an EXIF crate.

7. **The crosses are burned with a top hat beam profile** (0.6mm on this project, range 0.2-10mm). center_of_mass naturally finds the geometric center regardless of beam profile.

## GUI (Phase 2)

Use `eframe`/`egui` for a dark-themed GUI:
- Left: Preview showing scan with red dots (detected), green crosses (nominal), blue lines (distortion vectors)
- Right: Controls — Load Image, Columns/Rows/DPI inputs, Analyze button, Results display, Generate Coordinates button
- Theme: dark background `#2d2d2d`, matching the dxf-layerizer style

## Reference Files on This PC
- Recipe grid params: `C:\Lightsync\Galvo Scanner Distortion Correction and Calibration\galvo_calibration_grid_modified.rcp`
- LightSync measurements (ground truth): `C:\Program Files\NRG LightSync\NRG LightSync 1.10.3.1\Measurements\measurements_2026.03.03 11.23.27.txt`
- Sample import file: `C:\Users\User\Desktop\Atmus Recipes\Calibration_2026.02.09 8.28.11.txt`
- LightSync manual (import spec): `D:\dukane-lightsync\lightsync_manual.md` lines 2145-2170
- GUI style reference: `C:\Users\User\Projects\dxf-layerizer\src\dxf_layerizer\gui\app.py`

## Quick Verification Checklist
After building, test against Cal 3:
1. Run: `galvo-correction "C:\Users\User\Desktop\572141-01 Detect Calibration\L1 Calibration 3.jpg" --grid 13x11`
2. Expect: 143 crosses detected (or 142 minimum), pitch ≈ 14.92mm
3. Compare output against LightSync measurements file — deviations should be < 1mm on average
4. Import output .txt into LightSync via "Import Coordinates" — it should accept the file
5. Processing time should be < 4 seconds (ideally < 2 seconds)
