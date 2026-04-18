"""
Headless Shadow Pipeline Runner
================================
Processes the bedroom shadow sequence through all 4 preset pipelines
and saves the results as JPGs — no GUI required.

Pipelines:
  1. shadow_edge_painter  — Laplacian → dilate → MaxAccum → EdgeMagAccum
  2. shadow_temporal      — Laplacian → TemporalColorMap (blue→orange, max)
  3. shadow_decay         — Bilateral → DecayAccum (decay=0.96)
  4. shadow_slit_scan     — Bilateral → TemporalColorMap → SequentialStitch (step)

Results saved to: Digital_Sculpture_Studio/output_data/images/
"""

import os, glob, sys, time
import numpy as np
import cv2
from collections import deque

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FOLDER   = "/Users/tomlapann/Desktop/images:timelapse/bedroom shadow/data shadow averaged/"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "output_data", "images")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load image list
# ---------------------------------------------------------------------------
exts = ('*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff')
files = []
for e in exts:
    files.extend(glob.glob(os.path.join(FOLDER, e)))
files.sort()
N = len(files)
print(f"Found {N} images in {FOLDER}")
if N == 0:
    sys.exit("No images found — check the folder path.")

def load(path):
    """Load an image as float32 RGB (0-1)."""
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0

def save(img_float, name):
    """Save float32 RGB (0-1) as JPG at quality 95."""
    out = np.clip(img_float * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    path = os.path.join(OUT_DIR, name + ".jpg")
    cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  Saved: {path}")
    return path

def progress(i, total, label):
    pct = int(100 * i / total)
    bar = "#" * (pct // 5) + "." * (20 - pct // 5)
    print(f"\r  [{bar}] {pct:3d}%  frame {i}/{total}  {label}", end="", flush=True)

# ---------------------------------------------------------------------------
# Node math — pure numpy/cv2, no DPG
# ---------------------------------------------------------------------------

def edge_laplacian(img, val1=255, val2=80, blur_passes=6):
    """Laplacian edge finder matching EdgeFinderNode."""
    uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    for _ in range(blur_passes):
        uint8 = cv2.GaussianBlur(uint8, (3, 3), 0)
    if uint8.ndim == 3:
        gray = cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
    else:
        gray = uint8
    # val1 maps to kernel size
    k = 1
    if val1 > 50: k = 3
    if val1 > 150: k = 5
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    lap = np.absolute(lap)
    lap = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    f = lap.astype(np.float32) / 255.0
    return np.dstack([f, f, f])

def morph_dilate(img, strength=1):
    """Dilate matching MorphNode."""
    uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    out = cv2.dilate(uint8, kernel, iterations=strength)
    return out.astype(np.float32) / 255.0

def bilateral(img, d=9, sigma_color=60.0, sigma_space=60.0):
    """BilateralFilterNode."""
    uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = cv2.bilateralFilter(uint8, d, sigma_color, sigma_space)
    return out.astype(np.float32) / 255.0

def max_accum_step(acc, img, add_factor=0.3, sub_factor=0.75, gamma=1.2):
    """One frame of MaxAccumulatorNode. acc starts as None."""
    gray = np.mean(img[:, :, :3], axis=2).astype(np.float32)
    if acc is None:
        acc = np.zeros_like(gray)
    acc = acc + gray * add_factor
    acc_max = float(acc.max())
    if acc_max == 0:
        return acc, np.zeros((*gray.shape, 3), dtype=np.float32)
    low_ceil = acc_max * 0.1
    low_mask = acc < low_ceil
    norm = np.where(
        low_mask,
        (acc / (low_ceil + 1e-8)) * 0.5 * sub_factor,
        acc / acc_max
    ).astype(np.float32)
    norm = np.clip(norm, 0.0, 1.0)
    norm = np.power(norm, 1.0 / max(gamma, 0.01))
    norm = np.clip(norm, 0.0, 1.0)
    rgb = np.dstack([norm, norm, norm]).astype(np.float32)
    return acc, rgb

def edge_mag_accum_step(acc, img, threshold=0.15, edge_boost=6.0,
                         add_factor=0.1, sub_factor=0.65):
    """One frame of EdgeMagAccumulatorNode. acc starts as None."""
    gray = np.mean(img[:, :, :3], axis=2).astype(np.float32)
    h, w = gray.shape
    if acc is None:
        acc = np.full((h, w), 0.5, dtype=np.float32)
    gray8 = (gray * 255).astype(np.uint8)
    sx = cv2.Sobel(gray8, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray8, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sx**2 + sy**2) / 1020.0
    edge_mag = np.clip(edge_mag, 0, 1)
    effect = np.where(gray > threshold, add_factor, -sub_factor)
    edge_mult = np.where(edge_mag > 0, edge_boost, 1.0)
    acc = acc + gray * effect * edge_mult
    acc = np.clip(acc, -1e6, 1e6)
    acc_min, acc_max = float(acc.min()), float(acc.max())
    if acc_max > acc_min:
        norm = (acc - acc_min) / (acc_max - acc_min)
    else:
        norm = np.zeros_like(acc)
    norm = np.clip(norm, 0, 1)
    return acc, np.dstack([norm, norm, norm]).astype(np.float32)

def temporal_color_step(buf, img, buf_size=30,
                         early=(0.0, 0.15, 0.9), late=(1.0, 0.35, 0.0),
                         mode="max"):
    """One frame of TemporalColorMapNode."""
    gray = np.mean(img[:, :, :3], axis=2).astype(np.float32)
    buf.append(gray)
    while len(buf) > buf_size:
        buf.popleft()
    n = len(buf)
    stack  = np.stack(list(buf), axis=0)          # (N, H, W)
    bright = stack[:, :, :, np.newaxis]            # (N, H, W, 1)
    t_vals = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ec = np.array(early, dtype=np.float32)
    lc = np.array(late,  dtype=np.float32)
    colors = (ec[np.newaxis] * (1.0 - t_vals[:, np.newaxis])
              + lc[np.newaxis] * t_vals[:, np.newaxis])   # (N, 3)
    colors = colors[:, np.newaxis, np.newaxis, :]          # (N, 1, 1, 3)
    tinted = bright * colors                               # (N, H, W, 3)
    if mode == "add":
        canvas = np.sum(tinted, axis=0)
    else:
        canvas = np.max(tinted, axis=0)
    return np.clip(canvas, 0, 1).astype(np.float32)

def decay_accum_step(acc, img, decay=0.96):
    """One frame of DecayAccumulatorNode."""
    img = np.clip(img.astype(np.float32), 0, 1)
    if acc is None:
        acc = np.zeros_like(img)
    acc = acc * decay + img * (1.0 - decay)
    return np.clip(acc, 0, 1)

def stitch_step(canvas, draw_y, img, sample_y, sec_h=3, overlap=1,
                canvas_h=4860):
    """One strip of SequentialStitchNode."""
    h_src, w_src = img.shape[:2]
    if canvas is None:
        canvas = np.zeros((canvas_h, w_src, 3), dtype=np.float32)
    if draw_y >= canvas_h:
        return canvas, draw_y
    y0 = min(sample_y, max(0, h_src - sec_h))
    y1 = min(y0 + sec_h, h_src)
    strip = img[y0:y1, :, :3].copy()
    actual_h = strip.shape[0]
    if actual_h == 0:
        return canvas, draw_y
    # fade-in at top (0→1 over overlap rows)
    alpha = np.ones(actual_h, dtype=np.float32)
    if overlap > 0:
        fade_len = min(overlap, actual_h)
        alpha[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    alpha = alpha[:, np.newaxis, np.newaxis]
    paste_end = min(draw_y + actual_h, canvas_h)
    paste_h   = paste_end - draw_y
    strip_c   = strip[:paste_h]
    alpha_c   = alpha[:paste_h]
    canvas[draw_y:paste_end] = (
        canvas[draw_y:paste_end] * (1.0 - alpha_c) + strip_c * alpha_c
    )
    draw_y += max(1, actual_h - overlap)
    return canvas, draw_y

# ---------------------------------------------------------------------------
# Pipeline 1: Shadow Edge Painter
# ---------------------------------------------------------------------------
def run_edge_painter():
    print("\n[1/4] Shadow Edge Painter")
    max_acc = None
    edge_acc = None
    result = None
    for i, path in enumerate(files):
        progress(i + 1, N, "edge painter")
        img = load(path)
        if img is None: continue
        img = edge_laplacian(img, val1=255, val2=80, blur_passes=6)
        img = morph_dilate(img, strength=1)
        max_acc, img = max_accum_step(img, img,   # use img as first arg (fresh each time for max)
                                       add_factor=0.3, sub_factor=0.75, gamma=1.2)
        # Note: MaxAccum takes the whole stream, so we pass the dilated edges
        edge_acc, result = edge_mag_accum_step(edge_acc, img,
                                                threshold=0.15, edge_boost=6.0,
                                                add_factor=0.1, sub_factor=0.65)
    print()
    if result is not None:
        save(result, "shadow_edge_painter")

# Fix: max_accum needs its own accumulator separate from the input
def run_edge_painter_fixed():
    print("\n[1/4] Shadow Edge Painter")
    max_acc  = None
    edge_acc = None
    result   = None
    for i, path in enumerate(files):
        progress(i + 1, N, "edge painter")
        img = load(path)
        if img is None: continue
        edges = edge_laplacian(img, val1=255, val2=80, blur_passes=6)
        dilated = morph_dilate(edges, strength=1)
        max_acc, max_out = max_accum_step(max_acc, dilated,
                                           add_factor=0.3, sub_factor=0.75, gamma=1.2)
        edge_acc, result = edge_mag_accum_step(edge_acc, max_out,
                                                threshold=0.15, edge_boost=6.0,
                                                add_factor=0.1, sub_factor=0.65)
    print()
    if result is not None:
        save(result, "shadow_edge_painter")

# ---------------------------------------------------------------------------
# Pipeline 2: Shadow Temporal Trace
# ---------------------------------------------------------------------------
def run_temporal():
    print("\n[2/4] Shadow Temporal Trace")
    buf = deque()
    result = None
    for i, path in enumerate(files):
        progress(i + 1, N, "temporal")
        img = load(path)
        if img is None: continue
        edges = edge_laplacian(img, val1=255, val2=60, blur_passes=5)
        result = temporal_color_step(buf, edges, buf_size=30,
                                      early=(0.0, 0.15, 0.9),
                                      late=(1.0, 0.35, 0.0),
                                      mode="max")
    print()
    if result is not None:
        save(result, "shadow_temporal")

# ---------------------------------------------------------------------------
# Pipeline 3: Shadow Decay Ghost
# ---------------------------------------------------------------------------
def run_decay():
    print("\n[3/4] Shadow Decay Ghost")
    acc = None
    result = None
    for i, path in enumerate(files):
        progress(i + 1, N, "decay")
        img = load(path)
        if img is None: continue
        img = bilateral(img, d=9, sigma_color=60.0, sigma_space=60.0)
        acc = decay_accum_step(acc, img, decay=0.96)
        result = acc
    print()
    if result is not None:
        save(result, "shadow_decay")

# ---------------------------------------------------------------------------
# Pipeline 4: Shadow Slit Scan
# ---------------------------------------------------------------------------
def run_slit_scan():
    print("\n[4/4] Shadow Slit Scan")
    buf       = deque()
    canvas    = None
    draw_y    = 0
    result    = None
    sample_y  = 0.0   # start at top, step down 3px per frame
    step_size = 3
    canvas_h  = 4860
    sec_h     = 3
    overlap   = 1
    for i, path in enumerate(files):
        progress(i + 1, N, "slit scan")
        img = load(path)
        if img is None: continue
        h_src = img.shape[0]
        img = bilateral(img, d=7, sigma_color=50.0, sigma_space=50.0)
        colored = temporal_color_step(buf, img, buf_size=15,
                                       early=(0.0, 0.15, 0.9),
                                       late=(1.0, 0.35, 0.0),
                                       mode="max")
        sy = int(round(sample_y))
        canvas, draw_y = stitch_step(canvas, draw_y, colored, sy,
                                      sec_h=sec_h, overlap=overlap,
                                      canvas_h=canvas_h)
        sample_y = min(sample_y + step_size, h_src - sec_h)
        result = canvas
    print()
    if result is not None:
        save(result, "shadow_slit_scan")

# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    run_edge_painter_fixed()
    run_temporal()
    run_decay()
    run_slit_scan()
    elapsed = time.time() - t0
    print(f"\nAll done in {elapsed:.1f}s  →  {OUT_DIR}")
