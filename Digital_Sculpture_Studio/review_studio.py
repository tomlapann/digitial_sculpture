cur"""
Review Studio
-------------
Companion viewer for Digital Sculpture Studio exports.

Load up to 8 folders of image sequences and scrub them simultaneously.

  View: Detail  — solo panel, Fit or Crop mode
  View: Overlay — blend two panels with a math mode + strength slider
  View: Stack   — combine all loaded panels per-frame (Equal or Ramp weight)
                  Export Stack saves the composite sequence to a folder

Browse opens a native file picker. Pick any one image — the whole folder loads
and the frame slider jumps to that image.

Recent dropdown remembers last 8 folders.

Run:  python review_studio.py
"""

import dearpygui.dearpygui as dpg
import cv2
import numpy as np
import os
import glob
import subprocess
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# ── Constants ─────────────────────────────────────────────────────────

MAX_PANELS  = 8
MAX_RECENT  = 8
RECENT_FILE = os.path.expanduser('~/.review_studio_recent.json')

TEX_W, TEX_H       = 480, 360
DETAIL_W, DETAIL_H = 800, 600

THUMB_SIZES = {
    'Small':  (200, 150),
    'Medium': (320, 240),
    'Large':  (480, 360),
}

MATH_MODES = ['Add', 'Screen', 'Multiply', 'Overlay', 'Difference', 'Subtract', 'Average']

# ── Image helpers ─────────────────────────────────────────────────────

def _blank_thumb():
    return [0.10] * (TEX_W * TEX_H * 4)

def _blank_detail():
    return [0.10] * (DETAIL_W * DETAIL_H * 4)

def _to_rgba_f32(bgr, w, h):
    out = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    out = cv2.cvtColor(out, cv2.COLOR_BGR2RGBA)
    return (out.astype(np.float32) / 255.0).flatten().tolist()

def _load_thumb(path):
    img = cv2.imread(path)
    if img is None:
        return _blank_thumb()
    return _to_rgba_f32(img, TEX_W, TEX_H)

def _load_detail_fit(path):
    img = cv2.imread(path)
    if img is None:
        return _blank_detail()
    return _to_rgba_f32(img, DETAIL_W, DETAIL_H)

def _load_detail_crop(path):
    """Center-crop DETAIL_W×DETAIL_H at 1:1. Falls back to fit if source is smaller."""
    img = cv2.imread(path)
    if img is None:
        return _blank_detail()
    h, w = img.shape[:2]
    if w < DETAIL_W or h < DETAIL_H:
        return _load_detail_fit(path)
    x0 = (w - DETAIL_W) // 2
    y0 = (h - DETAIL_H) // 2
    crop = img[y0:y0 + DETAIL_H, x0:x0 + DETAIL_W]
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA)
    return (crop.astype(np.float32) / 255.0).flatten().tolist()

def _read_float(path, w=DETAIL_W, h=DETAIL_H):
    """Read image, resize to w×h, return HxWx3 float32 (0-1). Returns None on failure."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0

def _float_to_dpg(arr):
    """Convert HxWx3 float32 to flat RGBA list for DPG."""
    rgba = np.ones((*arr.shape[:2], 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr, 0.0, 1.0)
    return rgba.flatten().tolist()

def _apply_math(a, b, mode):
    """Blend two HxWx3 float32 arrays."""
    if mode == 'Add':
        return np.clip(a + b, 0.0, 1.0)
    if mode == 'Screen':
        return np.clip(1.0 - (1.0 - a) * (1.0 - b), 0.0, 1.0)
    if mode == 'Multiply':
        return np.clip(a * b, 0.0, 1.0)
    if mode == 'Overlay':
        return np.clip(np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b)), 0.0, 1.0)
    if mode == 'Difference':
        return np.abs(a - b)
    if mode == 'Subtract':
        return np.clip(a - b, 0.0, 1.0)
    if mode == 'Average':
        return (a + b) * 0.5
    return a

def _find_images(folder):
    files = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff'):
        files.extend(glob.glob(os.path.join(folder, ext)))
    files.sort()
    return files

# ── Recent folders ────────────────────────────────────────────────────

def _load_recent():
    try:
        with open(RECENT_FILE) as f:
            return json.load(f)
    except Exception:
        return []

def _save_recent(folder):
    folder = os.path.normpath(folder)
    recent = _load_recent()
    if folder in recent:
        recent.remove(folder)
    recent.insert(0, folder)
    recent = recent[:MAX_RECENT]
    try:
        with open(RECENT_FILE, 'w') as f:
            json.dump(recent, f)
    except Exception:
        pass
    return recent

def _recent_combo_items(recent):
    items = ['— recent —']
    items += [os.path.basename(r.rstrip('/\\')) or r for r in recent]
    return items

def _update_all_recent_combos(recent):
    items = _recent_combo_items(recent)
    for p in panels:
        dpg.configure_item(p['recent_id'], items=items)

# ── State ─────────────────────────────────────────────────────────────

master_frame      = 0
selected_panel    = 0
panels            = []
_pending_load     = {}
_export_running   = False
_panel_cache      = {}   # {panel_idx: (frame_idx, float_arr)} — 1-frame read cache

master_slider     = None
detail_tex_tag    = None
detail_info_tag   = None
detail_mode_tag   = None   # Fit / Crop (solo mode)
detail_view_tag   = None   # Detail / Overlay / Stack
detail_solo_grp   = None
overlay_grp       = None
stack_grp         = None
overlay_a_tag     = None
overlay_b_tag     = None
overlay_mode_tag  = None
overlay_str_tag   = None
stack_combine_tag = None
stack_math_tag    = None
stack_status_tag  = None
stack_export_btn  = None
stack_weight_tags = []

# ── Update logic ──────────────────────────────────────────────────────

def _show_thumb(p, idx):
    files = p['files']
    if not files:
        dpg.set_value(p['tex'],  _blank_thumb())
        dpg.set_value(p['info'], '—')
        return
    idx = max(0, min(idx, len(files) - 1))
    dpg.set_value(p['tex'], _load_thumb(files[idx]))
    dpg.set_value(p['info'], f"{idx + 1}/{len(files)}")

def _panel_float(panel_idx, frame_idx):
    """Return HxWx3 float32 for a panel at frame_idx. Caches last read per panel."""
    p = panels[panel_idx]
    if not p['files']:
        return None
    idx    = max(0, min(frame_idx, len(p['files']) - 1))
    cached = _panel_cache.get(panel_idx)
    if cached and cached[0] == idx:
        return cached[1]
    arr = _read_float(p['files'][idx])
    _panel_cache[panel_idx] = (idx, arr)
    return arr

def _update_detail_solo():
    p     = panels[selected_panel]
    files = p['files']
    if not files:
        dpg.set_value(detail_tex_tag,  _blank_detail())
        dpg.set_value(detail_info_tag, 'No images loaded in selected panel')
        return
    idx  = max(0, min(master_frame, len(files) - 1))
    path = files[idx]
    mode = dpg.get_value(detail_mode_tag)
    data = _load_detail_crop(path) if mode == 'Crop' else _load_detail_fit(path)
    dpg.set_value(detail_tex_tag, data)
    dpg.set_value(detail_info_tag,
                  f"Panel {selected_panel + 1}  ·  "
                  f"{idx + 1}/{len(files)}  ·  "
                  f"{os.path.basename(path)}  ·  [{mode}]")

def _update_overlay():
    a_idx    = int(dpg.get_value(overlay_a_tag)) - 1
    b_idx    = int(dpg.get_value(overlay_b_tag)) - 1
    mode     = dpg.get_value(overlay_mode_tag)
    strength = float(dpg.get_value(overlay_str_tag))
    img_a    = _panel_float(a_idx, master_frame)
    img_b    = _panel_float(b_idx, master_frame)
    if img_a is None and img_b is None:
        dpg.set_value(detail_tex_tag,  _blank_detail())
        dpg.set_value(detail_info_tag, 'No images loaded in selected panels')
        return
    blank = np.zeros((DETAIL_H, DETAIL_W, 3), dtype=np.float32)
    if img_a is None: img_a = blank
    if img_b is None: img_b = blank
    blended = _apply_math(img_a, img_b, mode)
    result  = img_a * (1.0 - strength) + blended * strength
    dpg.set_value(detail_tex_tag, _float_to_dpg(result))
    dpg.set_value(detail_info_tag,
                  f"Overlay  Panel {a_idx+1} {mode} Panel {b_idx+1}  "
                  f"·  Strength {strength:.2f}  ·  Frame {master_frame+1}")

def _on_stack_preset(sender, value):
    """Fill weight sliders from a preset then refresh."""
    n = MAX_PANELS
    if value == 'Ramp →':
        vals = [(i + 1) / n for i in range(n)]
    elif value == 'Ramp ←':
        vals = [(n - i) / n for i in range(n)]
    else:
        vals = [1.0] * n
    for tag, v in zip(stack_weight_tags, vals):
        dpg.set_value(tag, round(v, 3))
    _update_detail()

def _stack_weights_for(panel_indices):
    """Read per-panel sliders for given indices and normalize to sum=1."""
    raw   = [dpg.get_value(stack_weight_tags[i]) for i in panel_indices]
    total = sum(raw) or 1.0
    return [r / total for r in raw]

def _update_stack_preview():
    t0   = time.perf_counter()
    math = dpg.get_value(stack_math_tag)

    loaded = []
    for i in range(len(panels)):
        ta  = time.perf_counter()
        img = _panel_float(i, master_frame)
        tb  = time.perf_counter()
        hit = 'cache' if (_panel_cache.get(i) and _panel_cache[i][0] == max(0, min(master_frame, len(panels[i]['files']) - 1)) if panels[i]['files'] else False) else 'disk'
        if img is not None:
            loaded.append((i, img))
            print(f"[stack] P{i+1} {hit}: {tb-ta:.3f}s  shape={img.shape}")

    if not loaded:
        dpg.set_value(detail_tex_tag,  _blank_detail())
        dpg.set_value(detail_info_tag, 'No images loaded')
        return

    weights = _stack_weights_for([i for i, _ in loaded])

    t1     = time.perf_counter()
    result = np.zeros((DETAIL_H, DETAIL_W, 3), dtype=np.float32)
    for (_, img), w in zip(loaded, weights):
        result = _apply_math(result, img * w, math)
    t2 = time.perf_counter()
    print(f"[stack] math: {t2-t1:.3f}s")

    global _current_detail_img
    _current_detail_img = result
    dpg.set_value(detail_tex_tag, _float_to_dpg(result))
    t3 = time.perf_counter()
    print(f"[stack] dpg upload: {t3-t2:.3f}s  | total: {t3-t0:.3f}s")

    nums = ', '.join(str(i + 1) for i, _ in loaded)
    dpg.set_value(detail_info_tag,
                  f"Stack [{math}]  Panels {nums}  ·  Frame {master_frame+1}")

def _update_detail():
    view = dpg.get_value(detail_view_tag)
    if view == 'Overlay':
        _update_overlay()
    elif view == 'Stack':
        _update_stack_preview()
    else:
        _update_detail_solo()

def _refresh_all():
    for p in panels:
        _show_thumb(p, master_frame)
    _update_detail()

def _select_panel(idx):
    global selected_panel
    selected_panel = idx
    if dpg.get_value(detail_view_tag) == 'Detail':
        _update_detail_solo()

def _on_view_mode(sender, value):
    dpg.configure_item(detail_solo_grp, show=(value == 'Detail'))
    dpg.configure_item(overlay_grp,     show=(value == 'Overlay'))
    dpg.configure_item(stack_grp,       show=(value == 'Stack'))
    _update_detail()

# ── Panel loading ─────────────────────────────────────────────────────

def _load_panel(panel_idx, folder, jump_to_file=None):
    global master_frame
    p          = panels[panel_idx]
    p['files'] = _find_images(folder)
    _panel_cache.pop(panel_idx, None)   # old frames are stale
    name       = os.path.basename(folder.rstrip('/\\')) or folder
    dpg.set_value(p['lbl'], name)

    if jump_to_file and p['files']:
        norm = os.path.normpath(jump_to_file)
        for i, f in enumerate(p['files']):
            if os.path.normpath(f) == norm:
                master_frame = i
                dpg.set_value(master_slider, master_frame)
                break

    top = max((len(q['files']) for q in panels if q['files']), default=1)
    dpg.configure_item(master_slider, max_value=max(top - 1, 1))

    recent = _save_recent(folder)
    _update_all_recent_combos(recent)

    _show_thumb(p, master_frame)
    _update_detail()

# ── Stack export ──────────────────────────────────────────────────────

def _export_stack():
    global _export_running
    if _export_running:
        return
    _export_running = True
    dpg.configure_item(stack_export_btn, enabled=False, label='  Exporting…  ')
    script = (
        'set chosen to choose folder with prompt "Choose output folder for stack export"\n'
        'return POSIX path of chosen'
    )
    result     = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
    out_folder = result.stdout.strip().rstrip('/')
    if not out_folder:
        _export_running = False
        dpg.configure_item(stack_export_btn, enabled=True, label='  Export Stack Sequence  ')
        return

    math          = dpg.get_value(stack_math_tag)
    loaded_panels = [i for i in range(len(panels)) if panels[i]['files']]
    if not loaded_panels:
        dpg.set_value(stack_status_tag, 'No panels loaded.')
        _export_running = False
        dpg.configure_item(stack_export_btn, enabled=True, label='  Export Stack Sequence  ')
        return

    n_frames = max(len(panels[i]['files']) for i in loaded_panels)
    weights  = _stack_weights_for(loaded_panels)
    os.makedirs(out_folder, exist_ok=True)

    def _read_one(args):
        pi, frame_idx = args
        files = panels[pi]['files']
        path  = files[min(frame_idx, len(files) - 1)]
        t0    = time.perf_counter()
        img   = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        print(f"[export] P{pi+1} read {os.path.basename(path)}: {time.perf_counter()-t0:.3f}s  shape={img.shape if img is not None else None}")
        if img is None:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        return img.astype(np.float32) / 255.0

    def _run():
        global _export_running
        n_workers = min(len(loaded_panels), 4)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for frame_idx in range(n_frames):
                if frame_idx % 5 == 0:
                    dpg.set_value(stack_status_tag, f"Exporting {frame_idx + 1}/{n_frames}…")
                t_frame = time.perf_counter()

                # read all panels in parallel
                imgs_raw = list(pool.map(_read_one,
                                         [(pi, frame_idx) for pi in loaded_panels]))
                imgs = [img for img in imgs_raw if img is not None]
                if not imgs:
                    continue

                # align to first image's resolution
                ref_h, ref_w = imgs[0].shape[:2]
                imgs = [cv2.resize(img, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
                        if img.shape[:2] != (ref_h, ref_w) else img for img in imgs]

                t_math = time.perf_counter()
                result = np.zeros_like(imgs[0])
                for img, w in zip(imgs, weights[:len(imgs)]):
                    result = _apply_math(result, img * w, math)
                print(f"[export] frame {frame_idx+1} math: {time.perf_counter()-t_math:.3f}s")

                t_write = time.perf_counter()
                out_bgr  = (np.clip(result, 0, 1) * 255).astype(np.uint8)
                out_path = os.path.join(out_folder, f"stack_{frame_idx:04d}.png")
                cv2.imwrite(out_path, out_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                print(f"[export] frame {frame_idx+1} write: {time.perf_counter()-t_write:.3f}s  | total: {time.perf_counter()-t_frame:.3f}s")

        dpg.set_value(stack_status_tag,
                      f"Done — {n_frames} frames → {os.path.basename(out_folder)}/")
        _export_running = False
        dpg.configure_item(stack_export_btn, enabled=True, label='  Export Stack Sequence  ')

    threading.Thread(target=_run, daemon=True).start()

# ── File picker callbacks ─────────────────────────────────────────────

def _pick_file(default_folder=None):
    loc = ''
    if default_folder and os.path.isdir(default_folder):
        loc = f'default location POSIX file "{default_folder}"'
    script = (
        f'set chosen to choose file with prompt "Pick any image — the whole folder loads" {loc}\n'
        'return POSIX path of chosen'
    )
    result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
    return result.stdout.strip()

def _browse(panel_idx):
    def _run():
        recent  = _load_recent()
        default = recent[0] if recent else None
        picked  = _pick_file(default_folder=default)
        if picked:
            folder = os.path.dirname(picked)
            if folder:
                _pending_load[panel_idx] = (folder, picked)
    threading.Thread(target=_run, daemon=True).start()

def _on_recent(sender, value, user_data):
    if value == '— recent —':
        return
    recent = _load_recent()
    items  = _recent_combo_items(recent)
    try:
        folder_idx = items.index(value) - 1
    except ValueError:
        return
    if 0 <= folder_idx < len(recent):
        _load_panel(user_data, recent[folder_idx])

# ── Frame / size callbacks ────────────────────────────────────────────

def _on_slider(sender, value):
    global master_frame
    master_frame = int(value)
    _refresh_all()

def _step(delta):
    global master_frame
    master_frame = max(0, master_frame + delta)
    dpg.set_value(master_slider, master_frame)
    _refresh_all()

def _on_count(sender, value):
    count = int(value)
    for i, p in enumerate(panels):
        dpg.configure_item(p['group_id'], show=(i < count))

def _on_size(sender, value):
    w, h = THUMB_SIZES[value]
    for p in panels:
        dpg.configure_item(p['img_id'], width=w, height=h)

def _on_detail_mode(sender, value):
    _update_detail()

# ── Build UI ──────────────────────────────────────────────────────────

dpg.create_context()

master_slider     = dpg.generate_uuid()
detail_tex_tag    = dpg.generate_uuid()
detail_info_tag   = dpg.generate_uuid()
detail_mode_tag   = dpg.generate_uuid()
detail_view_tag   = dpg.generate_uuid()
detail_solo_grp   = dpg.generate_uuid()
overlay_grp       = dpg.generate_uuid()
overlay_a_tag     = dpg.generate_uuid()
overlay_b_tag     = dpg.generate_uuid()
overlay_mode_tag  = dpg.generate_uuid()
overlay_str_tag   = dpg.generate_uuid()
stack_grp         = dpg.generate_uuid()
stack_combine_tag = dpg.generate_uuid()
stack_math_tag    = dpg.generate_uuid()
stack_status_tag  = dpg.generate_uuid()
stack_export_btn  = dpg.generate_uuid()
stack_weight_tags = [dpg.generate_uuid() for _ in range(MAX_PANELS)]
main_win          = dpg.generate_uuid()
tex_tags          = []

with dpg.texture_registry():
    for _ in range(MAX_PANELS):
        t = dpg.generate_uuid()
        tex_tags.append(t)
        dpg.add_dynamic_texture(TEX_W, TEX_H, _blank_thumb(), tag=t)
    dpg.add_dynamic_texture(DETAIL_W, DETAIL_H, _blank_detail(), tag=detail_tex_tag)

dpg.create_viewport(title='Review Studio', width=1600, height=960)
dpg.setup_dearpygui()

init_w, init_h = THUMB_SIZES['Medium']
init_recent    = _recent_combo_items(_load_recent())
panel_nums     = [str(i + 1) for i in range(MAX_PANELS)]

with dpg.window(tag=main_win):

    # ── Top controls bar ────────────────────────────────────────────
    with dpg.group(horizontal=True):
        dpg.add_text('Panels:')
        dpg.add_input_int(
            default_value=4, min_value=1, max_value=MAX_PANELS,
            width=55, callback=_on_count
        )
        dpg.add_spacer(width=16)
        dpg.add_text('Thumb Size:')
        dpg.add_combo(
            list(THUMB_SIZES.keys()), default_value='Medium',
            width=100, callback=_on_size
        )
        dpg.add_spacer(width=16)
        dpg.add_text('Detail Mode:')
        dpg.add_combo(
            ['Fit', 'Crop'], default_value='Fit',
            width=80, tag=detail_mode_tag,
            callback=_on_detail_mode
        )

    dpg.add_separator()
    dpg.add_spacer(height=4)

    # ── Thumbnail row ────────────────────────────────────────────────
    with dpg.group(horizontal=True):
        for i in range(MAX_PANELS):
            lbl_id    = dpg.generate_uuid()
            info_id   = dpg.generate_uuid()
            img_id    = dpg.generate_uuid()
            group_id  = dpg.generate_uuid()
            recent_id = dpg.generate_uuid()
            panels.append({
                'files':     [],
                'tex':       tex_tags[i],
                'lbl':       lbl_id,
                'info':      info_id,
                'img_id':    img_id,
                'group_id':  group_id,
                'recent_id': recent_id,
            })
            with dpg.group(tag=group_id, show=(i < 4)):
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label=f' Browse {i + 1} ',
                        user_data=i,
                        callback=lambda s, a, u: _browse(u)
                    )
                    dpg.add_combo(
                        init_recent, default_value='— recent —',
                        width=150, tag=recent_id,
                        user_data=i, callback=_on_recent
                    )
                dpg.add_text(f'Panel {i + 1}', tag=lbl_id,
                             color=[160, 200, 230, 220])
                dpg.add_image(tex_tags[i],
                              width=init_w, height=init_h, tag=img_id)
                dpg.add_button(
                    label='  Detail ^  ',
                    user_data=i,
                    callback=lambda s, a, u: _select_panel(u)
                )
                dpg.add_text('—', tag=info_id, color=[130, 130, 130, 200])
            dpg.add_spacer(width=6)

    dpg.add_separator()
    dpg.add_spacer(height=4)

    # ── Detail / Overlay / Stack viewer ─────────────────────────────
    with dpg.group(horizontal=True):
        dpg.add_image(detail_tex_tag, width=DETAIL_W, height=DETAIL_H)
        dpg.add_spacer(width=14)
        with dpg.group():

            # View toggle — always visible
            with dpg.group(horizontal=True):
                dpg.add_text('View:')
                dpg.add_combo(
                    ['Detail', 'Overlay', 'Stack'],
                    default_value='Detail', width=110,
                    tag=detail_view_tag, callback=_on_view_mode
                )

            dpg.add_spacer(height=6)
            dpg.add_text('—', tag=detail_info_tag, color=[160, 200, 160, 200])
            dpg.add_spacer(height=10)

            # ── Detail controls ──────────────────────────────────
            with dpg.group(tag=detail_solo_grp, show=True):
                with dpg.group(horizontal=True):
                    dpg.add_text('Mode:')
                    dpg.add_combo(
                        ['Fit', 'Crop'], default_value='Fit',
                        width=80, tag=detail_mode_tag,
                        callback=_on_detail_mode
                    )
                dpg.add_spacer(height=6)
                dpg.add_text('Fit  — scaled to fill box',
                             color=[120, 120, 120, 200])
                dpg.add_text('Crop — 800×600 center crop, no blur',
                             color=[120, 120, 120, 200])

            # ── Overlay controls ─────────────────────────────────
            with dpg.group(tag=overlay_grp, show=False):
                with dpg.group(horizontal=True):
                    dpg.add_text('A:')
                    dpg.add_combo(panel_nums, default_value='1',
                                  width=48, tag=overlay_a_tag,
                                  callback=lambda s, v: _update_detail())
                    dpg.add_spacer(width=10)
                    dpg.add_text('B:')
                    dpg.add_combo(panel_nums, default_value='2',
                                  width=48, tag=overlay_b_tag,
                                  callback=lambda s, v: _update_detail())
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_text('Math:')
                    dpg.add_combo(MATH_MODES, default_value='Add',
                                  width=110, tag=overlay_mode_tag,
                                  callback=lambda s, v: _update_detail())
                dpg.add_spacer(height=6)
                dpg.add_text('Strength:')
                dpg.add_slider_float(
                    min_value=0.0, max_value=1.0, default_value=1.0,
                    width=220, tag=overlay_str_tag,
                    callback=lambda s, v: _update_detail()
                )

            # ── Stack controls ───────────────────────────────────
            with dpg.group(tag=stack_grp, show=False):
                with dpg.group(horizontal=True):
                    dpg.add_text('Math:')
                    dpg.add_combo(MATH_MODES, default_value='Add',
                                  width=110, tag=stack_math_tag,
                                  callback=lambda s, v: _update_detail())
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_text('Preset:')
                    dpg.add_combo(
                        ['Equal', 'Ramp →', 'Ramp ←'], default_value='Equal',
                        width=100, tag=stack_combine_tag,
                        callback=_on_stack_preset
                    )
                dpg.add_spacer(height=8)
                dpg.add_text('Panel weights  (0 = exclude):',
                             color=[140, 140, 140, 200])
                dpg.add_spacer(height=4)
                for _i in range(MAX_PANELS):
                    with dpg.group(horizontal=True):
                        dpg.add_text(f'P{_i + 1}', color=[160, 200, 230, 220])
                        dpg.add_slider_float(
                            min_value=0.0, max_value=2.0, default_value=1.0,
                            width=185, format='%.2f',
                            tag=stack_weight_tags[_i],
                            callback=lambda s, v: _update_detail()
                        )
                dpg.add_spacer(height=10)
                dpg.add_button(label='  Export Stack Sequence  ',
                               tag=stack_export_btn,
                               callback=lambda: threading.Thread(
                                   target=_export_stack, daemon=True).start())
                dpg.add_spacer(height=6)
                dpg.add_text('—', tag=stack_status_tag,
                             color=[180, 180, 120, 200])

    dpg.add_separator()
    dpg.add_spacer(height=6)

    # ── Frame controls ───────────────────────────────────────────────
    with dpg.group(horizontal=True):
        dpg.add_text('Frame  ')
        dpg.add_slider_int(
            label='', min_value=0, max_value=500,
            default_value=0, width=680,
            tag=master_slider, callback=_on_slider
        )
        dpg.add_spacer(width=10)
        dpg.add_button(label=' << -10 ', callback=lambda: _step(-10))
        dpg.add_button(label='  < -1  ', callback=lambda: _step(-1))
        dpg.add_button(label='  +1 >  ', callback=lambda: _step(1))
        dpg.add_button(label=' +10 >> ', callback=lambda: _step(10))

dpg.set_primary_window(main_win, True)
dpg.show_viewport()

while dpg.is_dearpygui_running():
    if _pending_load:
        idx, (folder, picked) = next(iter(_pending_load.items()))
        del _pending_load[idx]
        _load_panel(idx, folder, jump_to_file=picked)
    dpg.render_dearpygui_frame()

dpg.destroy_context()
