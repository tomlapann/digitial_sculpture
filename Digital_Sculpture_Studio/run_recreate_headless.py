"""
Headless Re-Create Runner
==========================
Reads every JSON from the re-Create folder, reconstructs the pipeline
in pure numpy/cv2 (no GUI), and runs it against the shadow dataset.

Results saved to: Digital_Sculpture_Studio/output_data/images/
Named after the original preset file (e.g. coolcombo_shadow.jpg)

Pipeline found in all presets:
  ImageSequence → Crop → Bilateral → Dilate(7) → Erode(6)
               → TimeGhost(15) → RollingAvg(5) → EdgeScroll
               → [EdgeMagAccum  OR  MaskStack]
"""

import os, glob, json, time, sys
import numpy as np
import cv2
from collections import deque

# ---------------------------------------------------------------------------
FOLDER   = "/Users/tomlapann/Desktop/images:timelapse/bedroom shadow/data shadow averaged/"
RECREATE = "/Users/tomlapann/Desktop/programing/digitial_sculpture/re-Create/"
OUT_DIR  = os.path.join(os.path.dirname(__file__), "output_data", "images", "shadow_recreate")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load image list
# ---------------------------------------------------------------------------
exts = ('*.jpg','*.jpeg','*.png','*.tif','*.tiff')
files = []
for e in exts:
    files.extend(glob.glob(os.path.join(FOLDER, e)))
files.sort()
N = len(files)
print(f"Found {N} images")
if N == 0:
    sys.exit("No images found.")

def load(path):
    bgr = cv2.imread(path)
    if bgr is None: return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

def save(img, name):
    out = np.clip(img * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    path = os.path.join(OUT_DIR, name + ".jpg")
    cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path

def progress(i, total):
    pct = int(100 * i / total)
    bar = "#" * (pct // 5) + "." * (20 - pct // 5)
    print(f"\r  [{bar}] {pct:3d}%  {i}/{total}", end="", flush=True)

# ---------------------------------------------------------------------------
# Node math — pure numpy/cv2
# ---------------------------------------------------------------------------

def do_crop(img, left, top, width, height):
    h, w = img.shape[:2]
    ix = max(0, min(int(left * w), w - 1))
    iy = max(0, min(int(top  * h), h - 1))
    iw = max(1, min(int(width  * w), w - ix))
    ih = max(1, min(int(height * h), h - iy))
    return img[iy:iy+ih, ix:ix+iw]

def do_bilateral(img, d, sigma_color, sigma_space):
    uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out   = cv2.bilateralFilter(uint8, d, sigma_color, sigma_space)
    return out.astype(np.float32) / 255.0

def do_morph(img, mode, strength):
    uint8  = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    if mode == "Dilate (Expand)":
        out = cv2.dilate(uint8, kernel, iterations=strength)
    else:
        out = cv2.erode(uint8, kernel, iterations=strength)
    return out.astype(np.float32) / 255.0

def do_time_ghost(img, memory, ghost_frames):
    if ghost_frames == 0 or memory is None:
        return img, img
    if memory.shape != img.shape:
        return img, img
    decay   = ghost_frames / (ghost_frames + 1.0)
    blended = img * (1.0 - decay) + memory * decay
    return blended, blended

def do_rolling_avg(buf, img, window):
    img = np.clip(img.astype(np.float32), 0, 1)
    if img.ndim == 2:
        img = np.dstack([img, img, img])
    elif img.shape[2] > 3:
        img = img[:, :, :3]
    if buf and buf[0].shape != img.shape:
        buf.clear()
    buf.append(img)
    while len(buf) > window:
        buf.popleft()
    return np.mean(np.stack(list(buf), axis=0), axis=0).astype(np.float32)

def do_edge_scroll(canvas, offset, img, blur_r, edge_blend, nonedge_blend,
                   decay, max_scroll, mode="White Edge Focus",
                   thresh=0.5, below=False):
    """Single frame of EdgeScrollNode."""
    h, w = img.shape[:2]
    uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if blur_r > 0:
        k = blur_r * 2 + 1
        uint8 = cv2.GaussianBlur(uint8, (k, k), 0)
    src_f      = uint8.astype(np.float32) / 255.0
    brightness = np.mean(src_f[:, :, :3], axis=2)

    if below:
        bin_mask = (brightness < thresh).astype(np.uint8)
    else:
        bin_mask = (brightness >= thresh).astype(np.uint8)
    eroded    = cv2.erode(bin_mask, np.ones((3,3), np.uint8), iterations=1)
    edge_mask = (bin_mask == 1) & (eroded == 0)

    target = 1.0 if mode == "White Edge Focus" else 0.0
    away   = 0.0 if mode == "White Edge Focus" else 1.0

    canvas_w = w + max_scroll
    if canvas is None or canvas.shape != (h, canvas_w, 3):
        bg = 1.0 if mode == "Black Edge Focus" else 0.0
        canvas = np.full((h, canvas_w, 3), bg, dtype=np.float32)
        offset = 0

    edge3 = np.dstack([edge_mask] * 3).astype(np.float32)
    cx0   = offset
    cx1   = min(cx0 + w, canvas_w)
    pw    = cx1 - cx0
    if pw <= 0:
        return canvas, offset

    cs  = canvas[:, cx0:cx1, :]
    es  = edge3[:, :pw, :]
    sf  = src_f[:, :pw, :]

    canvas[:, cx0:cx1, :] = np.where(
        es > 0,
        cs * (1.0 - edge_blend)   + target * edge_blend,
        cs * (1.0 - nonedge_blend) + away   * nonedge_blend
    ).astype(np.float32)

    if decay < 1.0:
        canvas *= decay
    if offset < max_scroll:
        offset += 1
    return canvas, offset

def do_edge_mag_accum(acc, img, threshold, edge_boost, add_factor, sub_factor):
    gray = np.mean(img[:, :, :3], axis=2).astype(np.float32)
    h, w = gray.shape
    if acc is None:
        acc = np.full((h, w), 0.5, dtype=np.float32)
    gray8 = (gray * 255).astype(np.uint8)
    sx = cv2.Sobel(gray8, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray8, cv2.CV_32F, 0, 1, ksize=3)
    em = np.clip(np.sqrt(sx**2 + sy**2) / 1020.0, 0, 1)
    effect = np.where(gray > threshold, add_factor, -sub_factor)
    mult   = np.where(em > 0, edge_boost, 1.0)
    acc    = np.clip(acc + gray * effect * mult, -1e6, 1e6)
    mn, mx = float(acc.min()), float(acc.max())
    norm   = (acc - mn) / (mx - mn) if mx > mn else np.zeros_like(acc)
    norm   = np.clip(norm, 0, 1)
    return acc, np.dstack([norm, norm, norm]).astype(np.float32)

def do_mask_stack(composite, img, threshold, add, sub, radius):
    h, w = img.shape[:2]
    if composite is None or composite.shape[:2] != (h, w):
        composite = np.ones((h, w, 3), dtype=np.float32)
    img = np.clip(img, 0, 1).astype(np.float32)
    blurred = cv2.GaussianBlur((img * 255).astype(np.uint8), (3, 3), 0).astype(np.float32) / 255.0
    brightness = np.mean(blurred[:, :, :3], axis=2)
    white_mask = (brightness > threshold).astype(np.uint8)
    kernel     = np.ones((3, 3), np.uint8)
    eroded     = cv2.erode(white_mask, kernel, iterations=1)
    edge_map   = ((white_mask == 1) & (eroded == 0)).astype(np.uint8)
    no_edge    = (1 - edge_map).astype(np.uint8)
    dist       = cv2.distanceTransform(no_edge, cv2.DIST_L2, 5)
    effect     = add * np.clip(1.0 - dist / max(radius, 1.0), 0.0, 1.0)
    effect3    = effect[:, :, np.newaxis]
    white3     = white_mask[:, :, np.newaxis].astype(np.float32)
    composite  = np.where(
        white3 > 0,
        np.where(effect3 > 0,
                 composite * (1.0 - effect3),
                 composite * (1.0 - sub) + sub),
        composite
    ).astype(np.float32)
    return np.clip(composite, 0, 1)

# ---------------------------------------------------------------------------
# Parse a preset JSON and extract the parameters we need
# ---------------------------------------------------------------------------

def parse_preset(path):
    with open(path) as f:
        data = json.load(f)
    nodes = data["nodes"]
    links = data["links"]

    # Build adjacency: target_node → source_node  (we follow the chain)
    # Skip viewer nodes
    def node_type(idx):
        return nodes[idx]["type"]

    def vals(idx):
        return nodes[idx].get("values", {})

    # Find the accumulator node (last non-viewer, non-exporter sink)
    acc_node = None
    for n in nodes:
        if n["type"] in ("EdgeMagAccumulatorNode", "MaskStackNode"):
            acc_node = n
            break

    if acc_node is None:
        return None   # skip if we can't identify the end

    acc_type = acc_node["type"]

    # --- Collect all param values by node type (first match) ---
    def first(t):
        for n in nodes:
            if n["type"] == t:
                return n.get("values", {})
        return {}

    crop_v    = first("CropNode")
    bilat_v   = first("BilateralFilterNode")
    morph_all = [n for n in nodes if n["type"] == "MorphNode"]
    dilate_v  = next((n["values"] for n in morph_all if n["values"].get("Mode","").startswith("Dilate")), {})
    erode_v   = next((n["values"] for n in morph_all if n["values"].get("Mode","").startswith("Erode")),  {})
    ghost_v   = first("TimeFeedbackNode")
    avg_v     = first("GroupedBlendNode")
    scroll_v  = first("EdgeScrollNode")
    acc_v     = acc_node["values"]

    return {
        "acc_type": acc_type,
        "crop":  {
            "left":   crop_v.get("Left (X)", 0.128),
            "top":    crop_v.get("Top (Y)",  0.291),
            "width":  crop_v.get("Width",    1.0),
            "height": crop_v.get("Height",   0.523),
        },
        "bilateral": {
            "d":           int(bilat_v.get("Diameter",    25)),
            "sigma_color": float(bilat_v.get("Sigma Color", 200.0)),
            "sigma_space": float(bilat_v.get("Sigma Space", 200.0)),
        },
        "dilate":  int(dilate_v.get("Strength", 7)),
        "erode":   int(erode_v.get("Strength",  6)),
        "ghost":   int(ghost_v.get("Ghost Frames", 15)),
        "avg":     int(avg_v.get("Window Size",  5)),
        "scroll": {
            "blur_r":     int(scroll_v.get("Blur Radius", 10)),
            "edge_blend": float(scroll_v.get("Edge Blend",     0.873)),
            "nonedge":    float(scroll_v.get("Non-Edge Blend", 0.0)),
            "decay":      float(scroll_v.get("Decay",          0.998)),
            "max_scroll": int(scroll_v.get("Max Scroll (px)",  1)),
        },
        "acc": acc_v,
    }

# ---------------------------------------------------------------------------
# Run one preset
# ---------------------------------------------------------------------------

def run_preset(name, cfg):
    print(f"\n  Running {name}  [{cfg['acc_type']}]")
    crop   = cfg["crop"]
    bil    = cfg["bilateral"]
    sc     = cfg["scroll"]

    ghost_mem  = None
    avg_buf    = deque()
    scroll_cv  = None
    scroll_off = 0
    acc_state  = None
    composite  = None
    result     = None

    for i, path in enumerate(files):
        progress(i + 1, N)
        img = load(path)
        if img is None: continue

        # 1. Crop
        img = do_crop(img, crop["left"], crop["top"], crop["width"], crop["height"])
        # 2. Bilateral
        img = do_bilateral(img, bil["d"], bil["sigma_color"], bil["sigma_space"])
        # 3. Dilate
        img = do_morph(img, "Dilate (Expand)", cfg["dilate"])
        # 4. Erode
        img = do_morph(img, "Erode (Shrink)", cfg["erode"])
        # 5. Time Ghost
        img, ghost_mem = do_time_ghost(img, ghost_mem, cfg["ghost"])
        # 6. Rolling Average
        img = do_rolling_avg(avg_buf, img, cfg["avg"])
        # 7. Edge Scroll
        scroll_cv, scroll_off = do_edge_scroll(
            scroll_cv, scroll_off, img,
            blur_r     = sc["blur_r"],
            edge_blend = sc["edge_blend"],
            nonedge_blend = sc["nonedge"],
            decay      = sc["decay"],
            max_scroll = sc["max_scroll"],
        )
        # Use the scroll canvas as input to accumulator
        acc_in = np.clip(scroll_cv, 0, 1) if scroll_cv is not None else img

        # 8. Accumulator
        if cfg["acc_type"] == "EdgeMagAccumulatorNode":
            av = cfg["acc"]
            acc_state, result = do_edge_mag_accum(
                acc_state, acc_in,
                threshold  = float(av.get("Threshold",  0.706)),
                edge_boost = float(av.get("Edge Boost", 12.46)),
                add_factor = float(av.get("Add Factor",  0.492)),
                sub_factor = float(av.get("Sub Factor",  0.754)),
            )
        else:  # MaskStackNode
            av = cfg["acc"]
            composite = do_mask_stack(
                composite, acc_in,
                threshold = float(av.get("Threshold",       0.77)),
                add       = float(av.get("Add (Darken)",     0.179)),
                sub       = float(av.get("Sub (Return)",     0.54)),
                radius    = float(av.get("Gradient Radius",  1.0)),
            )
            result = composite

    print()
    if result is not None:
        out_path = save(result, name + "_shadow")
        print(f"  → {out_path}")
    else:
        print(f"  ! No result produced for {name}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    json_files = sorted(glob.glob(os.path.join(RECREATE, "*.json")))
    print(f"Found {len(json_files)} preset files in re-Create/")

    t0 = time.time()
    for jf in json_files:
        name = os.path.splitext(os.path.basename(jf))[0]
        cfg  = parse_preset(jf)
        if cfg is None:
            print(f"  Skipping {name} (no recognisable accumulator)")
            continue
        run_preset(name, cfg)

    print(f"\nAll done in {time.time()-t0:.1f}s")
    print(f"Results in: {OUT_DIR}")
