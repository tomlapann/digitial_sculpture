"""
Photo Ranker — DearPyGui
─────────────────────────────────────────────────────────────
Two-phase workflow:
  Phase 1 — QUICK PICK : flip through every image, mark keep / skip
  Phase 2 — RANKING    : arrange the kept pile in order of preference

Quick Pick keys:  K = keep + advance   X = skip + advance
                  ← → navigate without changing decision
Rank keys:        ↑ ↓  move selected image up / down in rank
                  S = side-by-side   Z = zoom   F = fullscreen
"""

import dearpygui.dearpygui as dpg
import numpy as np
from PIL import Image
import os, json, csv

LIST_W   = 300    # left panel width
ZOOM_PX  = 290    # zoom popup square size
ZOOM_SRC = 290    # source pixels sampled for zoom


def _blank(w, h):
    return np.zeros((h, w, 4), dtype=np.float32)


def _pil_to_flat(pil, tw, th):
    """Letterbox a PIL image into a tw×th canvas; return flat float32 RGBA + metrics."""
    img = pil.convert("RGBA")
    img.thumbnail((tw, th), Image.LANCZOS)
    dw, dh = img.size
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 255))
    ox = (tw - dw) // 2
    oy = (th - dh) // 2
    canvas.paste(img, (ox, oy))
    arr = np.array(canvas, dtype=np.float32) / 255.0
    return arr.flatten(), dw, dh, ox, oy


class PhotoRanker:

    def __init__(self):
        # ─ image data ─
        self._folder  = None  # last loaded folder path (for reload)
        self.images   = []   # full list [{path, name, folder}] loaded from disk
        self._triage  = {}   # path → "keep" | "skip" | None (undecided)
        self._tri_idx = 0    # triage cursor position

        self.kept = []       # images sent to rank phase (subset of self.images)

        # ─ mode ─
        self._mode = "triage"   # "triage" | "rank"

        # ─ rank state ─
        self.sel_a = None
        self.sel_b = None
        self.sbs   = False

        # ─ display ─
        self.zoom_on    = True
        self.fullscreen = False
        self._pil_cache = {}
        self._pil_a     = None
        self._pil_b     = None
        self._disp_a    = None   # (dw, dh, ox, oy, tw, th, win_tag)
        self._tex_store = {}     # key → (tag, w, h)
        self._slider_lk = False

        dpg.create_context()
        dpg.create_viewport(title="Photo Ranker", width=1480, height=900)
        dpg.setup_dearpygui()

        with dpg.texture_registry():
            self._tex_zoom = dpg.add_dynamic_texture(
                ZOOM_PX, ZOOM_PX, _blank(ZOOM_PX, ZOOM_PX).flatten())

        self._build_ui()
        dpg.set_viewport_resize_callback(lambda *_: self._on_resize())

    # ─── sizing helpers ────────────────────────────────────────────────────────

    def _avail_h(self):
        return max(200, dpg.get_viewport_client_height() - 58)

    def _single_w(self):
        return max(200, dpg.get_viewport_client_width() - LIST_W - 14)

    def _sbs_w(self):
        return max(100, (dpg.get_viewport_client_width() - LIST_W - 20) // 2)

    def _get_tex(self, key, w, h):
        """Return a dynamic texture exactly w×h, recreating if size changed."""
        if key in self._tex_store:
            old_tag, ow, oh = self._tex_store[key]
            if ow == w and oh == h:
                return old_tag
            try:
                dpg.delete_item(old_tag)
            except Exception:
                pass
        new_tag = dpg.generate_uuid()
        with dpg.texture_registry():
            dpg.add_dynamic_texture(w, h, _blank(w, h).flatten(), tag=new_tag)
        self._tex_store[key] = (new_tag, w, h)
        return new_tag

    # ─── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        with dpg.window(label="Photo Ranker", tag="main_win",
                        no_scrollbar=True, menubar=True):
            with dpg.menu_bar():
                with dpg.menu(label="File"):
                    dpg.add_menu_item(label="Load Folder…",
                                      callback=lambda *_: dpg.show_item("folder_dlg"))
                    dpg.add_menu_item(label="Reload Folder (add new images)",
                                      callback=lambda *_: self._reload_folder())
                    dpg.add_separator()
                    dpg.add_menu_item(label="Load Rankings (JSON)…",
                                      callback=lambda *_: dpg.show_item("rank_dlg"))
                    dpg.add_separator()
                    dpg.add_menu_item(label="Export Rankings (JSON)",
                                      callback=lambda *_: self._export("json"))
                    dpg.add_menu_item(label="Export Rankings (CSV)",
                                      callback=lambda *_: self._export("csv"))
                with dpg.menu(label="View"):
                    dpg.add_menu_item(label="Side by Side  [S]",
                                      callback=lambda *_: self.toggle_sbs())
                    dpg.add_menu_item(label="Fullscreen    [F]",
                                      callback=lambda *_: self.toggle_fullscreen())
                    dpg.add_menu_item(label="Zoom on/off   [Z]",
                                      callback=lambda *_: self.toggle_zoom())

            with dpg.group(horizontal=True):
                self._build_list_panel()
                self._build_viewer()

        # ── dialogs ────────────────────────────────────────────────────────────
        with dpg.file_dialog(directory_selector=True, show=False,
                              callback=lambda _, a: self._folder_picked(a),
                              tag="folder_dlg", width=740, height=460):
            pass

        with dpg.file_dialog(directory_selector=False, show=False,
                              callback=lambda _, a: self._rankings_picked(a),
                              tag="rank_dlg", width=740, height=460):
            dpg.add_file_extension(".json", color=(100, 220, 100, 255))

        # ── zoom popup ────────────────────────────────────────────────────────
        with dpg.window(label="100% Zoom  [Z to toggle]", tag="zoom_win",
                        width=ZOOM_PX + 22, height=ZOOM_PX + 50,
                        show=False, no_scrollbar=True, no_collapse=True):
            dpg.add_image(self._tex_zoom, width=ZOOM_PX, height=ZOOM_PX)
            self._zoom_info = dpg.add_text("", color=(130, 130, 130))

        # ── key + mouse handlers ──────────────────────────────────────────────
        with dpg.handler_registry():
            dpg.add_key_press_handler(dpg.mvKey_F,
                callback=lambda *_: self.toggle_fullscreen())
            dpg.add_key_press_handler(dpg.mvKey_Z,
                callback=lambda *_: self.toggle_zoom())
            dpg.add_key_press_handler(dpg.mvKey_S,
                callback=lambda *_: self.toggle_sbs())
            # Triage controls
            dpg.add_key_press_handler(dpg.mvKey_K,
                callback=lambda *_: self._tri_keep())
            dpg.add_key_press_handler(dpg.mvKey_X,
                callback=lambda *_: self._tri_skip())
            dpg.add_key_press_handler(dpg.mvKey_Left,
                callback=lambda *_: self._tri_nav(-1))
            dpg.add_key_press_handler(dpg.mvKey_Right,
                callback=lambda *_: self._tri_nav(+1))
            # Rank controls (up/down move rank position)
            dpg.add_key_press_handler(dpg.mvKey_Up,
                callback=lambda *_: self._rank_move(-1))
            dpg.add_key_press_handler(dpg.mvKey_Down,
                callback=lambda *_: self._rank_move(+1))
            dpg.add_mouse_move_handler(
                callback=lambda *_: self._on_mouse_move())

        dpg.set_primary_window("main_win", True)

    def _build_list_panel(self):
        with dpg.child_window(width=LIST_W, height=-1, tag="list_win"):

            # ──────────────────────── TRIAGE PANEL ────────────────────────────
            with dpg.group(tag="triage_grp"):
                with dpg.group(horizontal=True):
                    dpg.add_text("QUICK PICK", color=(210, 185, 70))
                    dpg.add_spacer(width=30)
                    dpg.add_button(label="→ Ranking",
                                   callback=lambda *_: self._confirm_to_rank())

                dpg.add_separator()

                self._tri_counter = dpg.add_text(
                    "File > Load Folder to begin", color=(150, 150, 150))
                dpg.add_spacer(height=4)
                self._tri_folder_lbl = dpg.add_text(
                    "", wrap=292, color=(120, 120, 120))
                self._tri_name_lbl   = dpg.add_text(
                    "", wrap=292, color=(220, 220, 220))

                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="◀  Prev", width=143,
                                   callback=lambda *_: self._tri_nav(-1))
                    dpg.add_button(label="Next  ▶", width=143,
                                   callback=lambda *_: self._tri_nav(+1))

                dpg.add_spacer(height=8)
                self._tri_state_lbl = dpg.add_text(
                    "—  undecided  —", color=(140, 140, 140))
                dpg.add_spacer(height=6)

                dpg.add_button(label="  ✓   KEEP  [K]", width=290, height=42,
                               callback=lambda *_: self._tri_keep())
                dpg.add_spacer(height=4)
                dpg.add_button(label="  ✗   SKIP  [X]", width=290, height=42,
                               callback=lambda *_: self._tri_skip())
                dpg.add_spacer(height=4)
                dpg.add_button(label="  ↺   Undo / Undecide", width=290,
                               callback=lambda *_: self._tri_undecide())

                dpg.add_separator()
                self._tri_stats = dpg.add_text("", color=(130, 130, 130), wrap=290)
                dpg.add_separator()

                dpg.add_text("Send to Ranking:", color=(110, 110, 110))
                dpg.add_spacer(height=3)
                dpg.add_button(label="✓  Kept only", width=290,
                               callback=lambda *_: self._to_rank("kept"))
                dpg.add_spacer(height=3)
                dpg.add_button(label="✓ ?  Kept + undecided", width=290,
                               callback=lambda *_: self._to_rank("kept+undecided"))
                dpg.add_spacer(height=3)
                dpg.add_button(label="*  Everything (all images)", width=290,
                               callback=lambda *_: self._to_rank("all"))

            # ──────────────────────── RANK PANEL ──────────────────────────────
            with dpg.group(tag="rank_grp", show=False):
                with dpg.group(horizontal=True):
                    dpg.add_text("RANKING", color=(70, 185, 210))
                    dpg.add_spacer(width=40)
                    dpg.add_button(label="← Pick",
                                   callback=lambda *_: self._switch_mode("triage"))

                dpg.add_separator()
                self._rank_count_lbl = dpg.add_text("", color=(160, 160, 160))

                with dpg.child_window(height=290, tag="list_scroll", border=False):
                    pass

                dpg.add_separator()
                with dpg.group(horizontal=True):
                    for lbl, d in [("▲Top", -99999), ("▲Up", -1),
                                   ("▼Dn",  +1),     ("▼Bot", +99999)]:
                        dpg.add_button(label=lbl, width=68,
                                       callback=self._mover(d))

                dpg.add_spacer(height=3)
                dpg.add_text("Rank position:", color=(120, 120, 120))
                self._slider = dpg.add_slider_int(
                    label="", min_value=1, max_value=1, width=290,
                    callback=lambda _, v: self._slider_cb(v))

                dpg.add_spacer(height=2)
                with dpg.group(horizontal=True):
                    self._jump_box = dpg.add_input_int(
                        label="", width=80,
                        min_value=1, max_value=999,
                        min_clamped=True, max_clamped=True)
                    dpg.add_button(label="Jump to rank",
                                   callback=lambda *_: self._jump_cb())

                dpg.add_separator()
                self._lbl_a = dpg.add_text("A: —", wrap=292, color=(200, 200, 200))
                dpg.add_spacer(height=2)
                self._lbl_b = dpg.add_text("B: —", wrap=292, color=(100, 200, 150))
                dpg.add_spacer(height=6)
                dpg.add_text("Side-by-side:", color=(110, 110, 110))
                dpg.add_button(label="Set Selected → Side B", width=290,
                               callback=lambda *_: self._set_b())
                dpg.add_button(label="Swap A ↔ B",  width=290,
                               callback=lambda *_: self._swap_ab())
                dpg.add_button(label="Clear Side B", width=290,
                               callback=lambda *_: self._clear_b())
                dpg.add_separator()
                self._status = dpg.add_text("", color=(100, 100, 100), wrap=290)

    def _build_viewer(self):
        w  = self._single_w()
        h  = self._avail_h()
        sw = self._sbs_w()
        with dpg.child_window(width=-1, height=-1, tag="viewer_outer",
                               no_scrollbar=True, border=False):
            with dpg.group(horizontal=True, tag="img_row"):
                with dpg.child_window(tag="img_a_single", border=False,
                                       width=w, height=h):
                    dpg.add_image(self._get_tex("a_s", w, h),
                                   width=w, height=h, tag="img_a_wid")
                with dpg.child_window(tag="img_a_sbs", border=False,
                                       width=sw, height=h, show=False):
                    dpg.add_image(self._get_tex("a_sbs", sw, h),
                                   width=sw, height=h, tag="img_a_sbs_wid")
                with dpg.child_window(tag="img_b_sbs", border=False,
                                       width=sw, height=h, show=False):
                    dpg.add_image(self._get_tex("b_sbs", sw, h),
                                   width=sw, height=h, tag="img_b_wid")

    # ─── viewport resize ────────────────────────────────────────────────────────

    def _on_resize(self):
        h = self._avail_h()
        if not self.sbs:
            w = self._single_w()
            dpg.configure_item("img_a_single", width=w, height=h)
            tex = self._get_tex("a_s", w, h)
            dpg.configure_item("img_a_wid", texture_tag=tex, width=w, height=h)
            if self._pil_a:
                flat, dw, dh, ox, oy = _pil_to_flat(self._pil_a, w, h)
                dpg.set_value(tex, flat)
                self._disp_a = (dw, dh, ox, oy, w, h, "img_a_single")
        else:
            sw = self._sbs_w()
            dpg.configure_item("img_a_sbs", width=sw, height=h)
            dpg.configure_item("img_b_sbs", width=sw, height=h)
            tex_a = self._get_tex("a_sbs", sw, h)
            tex_b = self._get_tex("b_sbs", sw, h)
            dpg.configure_item("img_a_sbs_wid", texture_tag=tex_a, width=sw, height=h)
            dpg.configure_item("img_b_wid",     texture_tag=tex_b, width=sw, height=h)
            if self._pil_a:
                flat, dw, dh, ox, oy = _pil_to_flat(self._pil_a, sw, h)
                dpg.set_value(tex_a, flat)
                self._disp_a = (dw, dh, ox, oy, sw, h, "img_a_sbs")
            if self._pil_b:
                flat, *_ = _pil_to_flat(self._pil_b, sw, h)
                dpg.set_value(tex_b, flat)

    # ─── folder loading ─────────────────────────────────────────────────────────

    def _folder_picked(self, app_data):
        folder = ""
        if isinstance(app_data, dict):
            folder = (app_data.get("file_path_name") or
                      app_data.get("current_path") or "")
        if folder and os.path.isdir(folder):
            self._load_folder(folder)

    def _load_folder(self, folder):
        exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}
        files = []
        for dirpath, dirs, fnames in os.walk(folder):
            dirs.sort()
            for fname in sorted(fnames):
                if os.path.splitext(fname)[1].lower() not in exts:
                    continue
                full = os.path.join(dirpath, fname)
                # Use immediate parent folder as a disambiguating prefix when
                # the image is nested (not directly inside the chosen root).
                if dirpath == folder:
                    folder_prefix = ""
                else:
                    folder_prefix = os.path.basename(dirpath)
                files.append({
                    "path":   full,
                    "name":   fname,
                    "folder": folder_prefix,
                })

        if not files:
            dpg.set_value(self._tri_counter, "No images found in folder.")
            return

        self._folder  = folder
        self._pil_cache.clear()
        self.images   = files
        self._triage  = {img["path"]: None for img in files}
        self._tri_idx = 0
        self.kept     = []
        self.sel_a    = None
        self.sel_b    = None
        self._pil_a   = None
        self._pil_b   = None

        self._switch_mode("triage")
        self._tri_update_ui()
        self._render_triage(0)

    def _reload_folder(self):
        """Re-scan the same folder and add any new images as undecided.
        Existing keep/skip decisions and the current ranking are preserved."""
        if not self._folder:
            self._set_any_status("No folder loaded yet — use File > Load Folder first.")
            return

        exts = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}
        known = {img["path"] for img in self.images}
        new_files = []

        for dirpath, dirs, fnames in os.walk(self._folder):
            dirs.sort()
            for fname in sorted(fnames):
                if os.path.splitext(fname)[1].lower() not in exts:
                    continue
                full = os.path.join(dirpath, fname)
                if full in known:
                    continue
                folder_prefix = (
                    "" if dirpath == self._folder
                    else os.path.basename(dirpath)
                )
                new_files.append({
                    "path":   full,
                    "name":   fname,
                    "folder": folder_prefix,
                })

        if not new_files:
            self._set_any_status("No new images found in the folder.")
            return

        # Append new images; mark them undecided so they appear in Quick Pick
        self.images.extend(new_files)
        for img in new_files:
            self._triage[img["path"]] = None

        added = len(new_files)
        # Jump Quick Pick cursor to the first new image
        self._tri_idx = len(self.images) - added
        self._switch_mode("triage")
        self._tri_update_ui()
        self._render_triage(self._tri_idx)
        self._set_any_status(f"Added {added} new image{'s' if added != 1 else ''}.")

    def _get_pil(self, path):
        if path not in self._pil_cache:
            try:
                self._pil_cache[path] = Image.open(path).convert("RGB")
            except Exception:
                return None
        return self._pil_cache[path]

    # ─── triage logic ──────────────────────────────────────────────────────────

    def _tri_update_ui(self):
        n = len(self.images)
        if n == 0:
            return
        idx = self._tri_idx
        img = self.images[idx]

        dpg.set_value(self._tri_counter,    f"Image {idx+1} of {n}")
        dpg.set_value(self._tri_folder_lbl, img.get("folder", ""))
        dpg.set_value(self._tri_name_lbl,   img["name"])

        state = self._triage.get(img["path"])
        if state == "keep":
            dpg.set_value(self._tri_state_lbl, "✓  KEPT")
            dpg.configure_item(self._tri_state_lbl, color=(80, 220, 100))
        elif state == "skip":
            dpg.set_value(self._tri_state_lbl, "✗  SKIPPED")
            dpg.configure_item(self._tri_state_lbl, color=(220, 90, 90))
        else:
            dpg.set_value(self._tri_state_lbl, "—  undecided  —")
            dpg.configure_item(self._tri_state_lbl, color=(140, 140, 140))

        kept      = sum(1 for v in self._triage.values() if v == "keep")
        skipped   = sum(1 for v in self._triage.values() if v == "skip")
        undecided = n - kept - skipped
        dpg.set_value(self._tri_stats,
            f"✓ Kept:       {kept}\n"
            f"✗ Skipped:    {skipped}\n"
            f"? Undecided:  {undecided}\n"
            f"\nTotal:  {n}")

    def _tri_nav(self, delta):
        if not self.images or self._mode != "triage":
            return
        self._tri_idx = (self._tri_idx + delta) % len(self.images)
        self._tri_update_ui()
        self._render_triage(self._tri_idx)

    def _tri_keep(self):
        if not self.images or self._mode != "triage":
            return
        self._triage[self.images[self._tri_idx]["path"]] = "keep"
        self._tri_advance()

    def _tri_skip(self):
        if not self.images or self._mode != "triage":
            return
        self._triage[self.images[self._tri_idx]["path"]] = "skip"
        self._tri_advance()

    def _tri_undecide(self):
        if not self.images or self._mode != "triage":
            return
        self._triage[self.images[self._tri_idx]["path"]] = None
        self._tri_update_ui()

    def _tri_advance(self):
        """Jump to the next undecided image; fall back to sequential if all decided."""
        n     = len(self.images)
        start = self._tri_idx
        for step in range(1, n + 1):
            candidate = (start + step) % n
            if self._triage.get(self.images[candidate]["path"]) is None:
                self._tri_idx = candidate
                self._tri_update_ui()
                self._render_triage(self._tri_idx)
                return
        # All decided — just move forward one
        self._tri_idx = (start + 1) % n
        self._tri_update_ui()
        self._render_triage(self._tri_idx)

    def _to_rank(self, which):
        if which == "kept":
            pool = [img for img in self.images
                    if self._triage.get(img["path"]) == "keep"]
        elif which == "kept+undecided":
            pool = [img for img in self.images
                    if self._triage.get(img["path"]) != "skip"]
        else:
            pool = list(self.images)

        if not pool:
            dpg.set_value(self._tri_stats,
                "Nothing to rank — mark some images with K first.")
            return

        self.kept  = pool
        self.sel_a = 0
        self.sel_b = None
        self._pil_b = None
        n = len(pool)
        dpg.configure_item(self._slider,     max_value=n)
        dpg.configure_item(self._jump_box,   max_value=n)
        dpg.set_value(self._rank_count_lbl,  f"{n} images")
        self._switch_mode("rank")
        self._refresh_list()
        self._render_a(0)

    def _confirm_to_rank(self):
        self._to_rank("kept+undecided")

    # ─── mode switch ───────────────────────────────────────────────────────────

    def _switch_mode(self, mode):
        self._mode = mode
        if mode == "triage":
            dpg.show_item("triage_grp")
            dpg.hide_item("rank_grp")
            dpg.hide_item("zoom_win")
            # Force single-view for triage
            self.sbs = False
            dpg.show_item("img_a_single")
            dpg.hide_item("img_a_sbs")
            dpg.hide_item("img_b_sbs")
            if self.images:
                self._tri_update_ui()
                self._render_triage(self._tri_idx)
        else:
            dpg.hide_item("triage_grp")
            dpg.show_item("rank_grp")

    # ─── rankings load/save ─────────────────────────────────────────────────────

    def _rankings_picked(self, app_data):
        path = ""
        if isinstance(app_data, dict):
            path = (app_data.get("file_path_name") or "")
        if not path or not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:
            dpg.set_value(self._status, "Could not read rankings file.")
            return

        ranked = sorted(data, key=lambda x: x.get("rank", 9999))

        if not self.images:
            # Auto-load the folder from saved paths
            folders = {os.path.dirname(e["path"]) for e in ranked if "path" in e}
            if len(folders) == 1:
                self._load_folder(next(iter(folders)))
            else:
                self._set_any_status("Load the folder first, then load rankings.")
                return

        by_path = {img["path"]: img for img in self.images}
        new_order = []
        for entry in ranked:
            p = entry.get("path", "")
            if p in by_path:
                new_order.append(by_path.pop(p))
        new_order.extend(by_path.values())

        self.kept  = new_order
        self.sel_a = 0
        self.sel_b = None
        n = len(self.kept)
        dpg.configure_item(self._slider,    max_value=n)
        dpg.configure_item(self._jump_box,  max_value=n)
        dpg.set_value(self._rank_count_lbl, f"{n} images")
        self._switch_mode("rank")
        self._refresh_list()
        self._render_a(0)
        dpg.set_value(self._status, f"Rankings loaded: {os.path.basename(path)}")

    def _set_any_status(self, msg):
        try:
            dpg.set_value(self._tri_stats, msg)
        except Exception:
            pass
        try:
            dpg.set_value(self._status, msg)
        except Exception:
            pass

    # ─── ranked list ───────────────────────────────────────────────────────────

    def _mover(self, delta):
        return lambda *_: self._rank_move(delta)

    def _refresh_list(self):
        dpg.delete_item("list_scroll", children_only=True)
        for i, img in enumerate(self.kept):
            a_mark = "A" if i == self.sel_a else " "
            b_mark = "B" if i == self.sel_b else " "
            badge  = (f"[{a_mark}{b_mark}] "
                      if (i == self.sel_a or i == self.sel_b) else "      ")
            folder = img.get("folder", "")
            suffix = f"  ·{folder}" if folder else ""
            dpg.add_selectable(
                label=f" #{i+1:>3}  {badge}{img['name']}{suffix}",
                default_value=(i == self.sel_a),
                tag=f"li_{i}",
                callback=self._picker(i),
                parent="list_scroll",
            )
        self._sync_labels()
        self._slider_lk = True
        dpg.set_value(self._slider, (self.sel_a or 0) + 1)
        self._slider_lk = False

    def _picker(self, idx):
        return lambda *_: self._pick(idx)

    def _pick(self, idx):
        old = self.sel_a
        self.sel_a = idx
        for i in {old, idx}:
            if i is not None and 0 <= i < len(self.kept):
                try:
                    dpg.set_value(f"li_{i}", i == self.sel_a)
                    self._update_list_label(i)
                except Exception:
                    pass
        self._render_a(idx)
        self._sync_labels()
        self._slider_lk = True
        dpg.set_value(self._slider, idx + 1)
        self._slider_lk = False

    def _update_list_label(self, i):
        if i is None or i >= len(self.kept):
            return
        img    = self.kept[i]
        a_mark = "A" if i == self.sel_a else " "
        b_mark = "B" if i == self.sel_b else " "
        badge  = (f"[{a_mark}{b_mark}] "
                  if (i == self.sel_a or i == self.sel_b) else "      ")
        folder = img.get("folder", "")
        suffix = f"  ·{folder}" if folder else ""
        try:
            dpg.configure_item(f"li_{i}",
                label=f" #{i+1:>3}  {badge}{img['name']}{suffix}")
        except Exception:
            pass

    def _sync_labels(self):
        if self.sel_a is not None and self.sel_a < len(self.kept):
            img    = self.kept[self.sel_a]
            pil    = self._get_pil(img["path"])
            dim    = f"  {pil.width}×{pil.height}" if pil else ""
            folder = img.get("folder", "")
            prefix = f"{folder} / " if folder else ""
            dpg.set_value(self._lbl_a,
                f"A: #{self.sel_a+1}  {prefix}{img['name']}{dim}")
        else:
            dpg.set_value(self._lbl_a, "A: —")

        if self.sel_b is not None and self.sel_b < len(self.kept):
            img    = self.kept[self.sel_b]
            folder = img.get("folder", "")
            prefix = f"{folder} / " if folder else ""
            dpg.set_value(self._lbl_b,
                f"B: #{self.sel_b+1}  {prefix}{img['name']}")
        else:
            dpg.set_value(self._lbl_b, "B: —")

    def _set_b(self):
        if self.sel_a is None:
            return
        old_b = self.sel_b
        self.sel_b = self.sel_a
        for i in {old_b, self.sel_b}:
            if i is not None:
                self._update_list_label(i)
        self._sync_labels()
        if self.sbs:
            self._render_b(self.sel_b)

    def _swap_ab(self):
        if self.sel_a is None or self.sel_b is None:
            return
        self.sel_a, self.sel_b = self.sel_b, self.sel_a
        self._refresh_list()
        self._render_a(self.sel_a)
        if self.sbs:
            self._render_b(self.sel_b)

    def _clear_b(self):
        old_b  = self.sel_b
        self.sel_b  = None
        self._pil_b = None
        if old_b is not None:
            self._update_list_label(old_b)
        self._sync_labels()

    # ─── reordering ────────────────────────────────────────────────────────────

    def _rank_move(self, delta):
        if self._mode != "rank" or self.sel_a is None or not self.kept:
            return
        old = self.sel_a
        new = max(0, min(len(self.kept) - 1, old + delta))
        if new == old:
            return
        self.kept.insert(new, self.kept.pop(old))
        if self.sel_b is not None:
            if self.sel_b == old:
                self.sel_b = new
            elif old < self.sel_b <= new:
                self.sel_b -= 1
            elif new <= self.sel_b < old:
                self.sel_b += 1
        self.sel_a = new
        self._refresh_list()

    def _slider_cb(self, val):
        if self._slider_lk or self.sel_a is None:
            return
        target = max(0, min(len(self.kept) - 1, int(val) - 1))
        if target == self.sel_a:
            return
        self.kept.insert(target, self.kept.pop(self.sel_a))
        self.sel_a = target
        self._refresh_list()

    def _jump_cb(self):
        rank = dpg.get_value(self._jump_box) - 1
        rank = max(0, min(len(self.kept) - 1, rank))
        if self.sel_a is not None and rank != self.sel_a:
            self.kept.insert(rank, self.kept.pop(self.sel_a))
            self.sel_a = rank
            self._refresh_list()

    # ─── image rendering ───────────────────────────────────────────────────────

    def _render_triage(self, idx):
        if not self.images or idx >= len(self.images):
            return
        pil = self._get_pil(self.images[idx]["path"])
        if pil is None:
            return
        self._pil_a = pil
        w   = self._single_w()
        h   = self._avail_h()
        tex = self._get_tex("a_s", w, h)
        flat, dw, dh, ox, oy = _pil_to_flat(pil, w, h)
        dpg.set_value(tex, flat)
        dpg.configure_item("img_a_wid",    texture_tag=tex, width=w, height=h)
        dpg.configure_item("img_a_single", width=w, height=h)
        self._disp_a = (dw, dh, ox, oy, w, h, "img_a_single")

    def _render_a(self, idx):
        if not self.kept or idx >= len(self.kept):
            return
        pil = self._get_pil(self.kept[idx]["path"])
        if pil is None:
            return
        self._pil_a = pil
        h = self._avail_h()

        if not self.sbs:
            w   = self._single_w()
            tex = self._get_tex("a_s", w, h)
            flat, dw, dh, ox, oy = _pil_to_flat(pil, w, h)
            dpg.set_value(tex, flat)
            dpg.configure_item("img_a_wid",    texture_tag=tex, width=w, height=h)
            dpg.configure_item("img_a_single", width=w, height=h)
            self._disp_a = (dw, dh, ox, oy, w, h, "img_a_single")
        else:
            sw  = self._sbs_w()
            tex = self._get_tex("a_sbs", sw, h)
            flat, dw, dh, ox, oy = _pil_to_flat(pil, sw, h)
            dpg.set_value(tex, flat)
            dpg.configure_item("img_a_sbs_wid", texture_tag=tex, width=sw, height=h)
            dpg.configure_item("img_a_sbs",     width=sw, height=h)
            self._disp_a = (dw, dh, ox, oy, sw, h, "img_a_sbs")

        img    = self.kept[idx]
        folder = img.get("folder", "")
        prefix = f"{folder} / " if folder else ""
        dpg.set_value(self._status,
            f"#{idx+1}  {prefix}{img['name']}\n{pil.width}×{pil.height} px")

    def _render_b(self, idx):
        if not self.kept or idx is None or idx >= len(self.kept):
            return
        pil = self._get_pil(self.kept[idx]["path"])
        if pil is None:
            return
        self._pil_b = pil
        sw  = self._sbs_w()
        h   = self._avail_h()
        tex = self._get_tex("b_sbs", sw, h)
        flat, *_ = _pil_to_flat(pil, sw, h)
        dpg.set_value(tex, flat)
        dpg.configure_item("img_b_wid", texture_tag=tex, width=sw, height=h)
        dpg.configure_item("img_b_sbs", width=sw, height=h)

    # ─── toggles ───────────────────────────────────────────────────────────────

    def toggle_sbs(self):
        if self._mode != "rank":
            return
        self.sbs = not self.sbs
        if self.sbs:
            dpg.hide_item("img_a_single")
            sw = self._sbs_w()
            h  = self._avail_h()
            dpg.configure_item("img_a_sbs", width=sw, height=h, show=True)
            dpg.configure_item("img_b_sbs", width=sw, height=h, show=True)
            if self._pil_a and self.sel_a is not None:
                self._render_a(self.sel_a)
            if self.sel_b is None and self.kept:
                self.sel_b = (self.sel_a + 1) % len(self.kept)
                self._refresh_list()
            if self.sel_b is not None:
                self._render_b(self.sel_b)
        else:
            dpg.show_item("img_a_single")
            dpg.hide_item("img_a_sbs")
            dpg.hide_item("img_b_sbs")
            dpg.hide_item("zoom_win")
            if self._pil_a and self.sel_a is not None:
                self._render_a(self.sel_a)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        dpg.toggle_viewport_fullscreen()   # _on_resize fires via callback

    def toggle_zoom(self):
        self.zoom_on = not self.zoom_on
        if not self.zoom_on:
            dpg.hide_item("zoom_win")

    # ─── hover zoom ────────────────────────────────────────────────────────────

    def _on_mouse_move(self):
        if not self.zoom_on or self._pil_a is None or self._disp_a is None:
            if dpg.is_item_shown("zoom_win"):
                dpg.hide_item("zoom_win")
            return

        mx, my = dpg.get_mouse_pos(local=False)
        dw, dh, ox, oy, *_, win_tag = self._disp_a

        try:
            rmin = dpg.get_item_rect_min(win_tag)
        except Exception:
            return

        lx = mx - rmin[0] - ox
        ly = my - rmin[1] - oy

        if lx < 0 or ly < 0 or lx >= dw or ly >= dh:
            dpg.hide_item("zoom_win")
            return

        pil     = self._pil_a
        sw, sh  = pil.size
        sx = int(lx * sw / dw)
        sy = int(ly * sh / dh)

        half = ZOOM_SRC // 2
        x1 = max(0, sx - half);  x2 = min(sw, x1 + ZOOM_SRC)
        y1 = max(0, sy - half);  y2 = min(sh, y1 + ZOOM_SRC)
        x1 = max(0, x2 - ZOOM_SRC)
        y1 = max(0, y2 - ZOOM_SRC)

        crop   = pil.crop((x1, y1, x2, y2)).convert("RGBA")
        canvas = Image.new("RGBA", (ZOOM_PX, ZOOM_PX), (0, 0, 0, 255))
        c = crop.copy()
        c.thumbnail((ZOOM_PX, ZOOM_PX), Image.NEAREST)
        canvas.paste(c, (0, 0))

        arr = np.array(canvas, dtype=np.float32) / 255.0
        dpg.set_value(self._tex_zoom, arr.flatten())
        dpg.set_value(self._zoom_info,
                      f"  {sx},{sy}   {x2-x1}×{y2-y1} px at 100%")

        vw = dpg.get_viewport_width()
        vh = dpg.get_viewport_height()
        wx, wy = mx + 22, my + 22
        if wx + ZOOM_PX + 30 > vw:
            wx = mx - ZOOM_PX - 28
        if wy + ZOOM_PX + 60 > vh:
            wy = my - ZOOM_PX - 50
        dpg.set_item_pos("zoom_win", [wx, wy])
        dpg.show_item("zoom_win")

    # ─── export ────────────────────────────────────────────────────────────────

    def _export(self, fmt):
        source = self.kept if self.kept else []
        if not source:
            self._set_any_status("Nothing to export — go to Ranking first.")
            return
        folder = os.path.dirname(source[0]["path"])
        if fmt == "json":
            out = os.path.join(folder, "photo_rankings.json")
            with open(out, "w") as f:
                json.dump(
                    [{"rank":     i + 1,
                      "filename": img["name"],
                      "folder":   img.get("folder", ""),
                      "path":     img["path"]}
                     for i, img in enumerate(source)],
                    f, indent=2)
        else:
            out = os.path.join(folder, "photo_rankings.csv")
            with open(out, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["rank", "folder", "filename", "path"])
                for i, img in enumerate(source):
                    w.writerow([i + 1, img.get("folder", ""),
                                img["name"], img["path"]])
        self._set_any_status(f"Saved: {os.path.basename(out)}")

    # ─── run ───────────────────────────────────────────────────────────────────

    def run(self):
        dpg.show_viewport()
        dpg.start_dearpygui()
        dpg.destroy_context()


if __name__ == "__main__":
    PhotoRanker().run()
