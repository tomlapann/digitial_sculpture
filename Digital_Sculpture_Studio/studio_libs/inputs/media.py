import dearpygui.dearpygui as dpg
import cv2
import numpy as np
import os
import glob
import time
from ..base import BaseNode

class VideoLoaderNode(BaseNode):
    """
    Video File Loader
    -----------------
    Loads a video file (MP4, MOV, AVI, etc.) and feeds frames into the pipeline.

    FRAME SLIDER — scrub to any frame manually.
    PLAY         — plays back in real time at the rate set in the pipeline.
    LOOP         — when the last frame is reached, jump back to the start.

    BATCH PROCESSING:
      Set Start, End, and Step frames, then click RUN BATCH to process
      every Nth frame through the full pipeline. Any connected Image
      Exporter or PLY Exporter will save one file per frame automatically.

    TIP: Hit [ Reset Frame ] on the top bar to jump all loaders back to
    frame 0 without touching the node.
    """
    def build_ui(self):
        self.output_id = dpg.generate_uuid()
        self.path_id = dpg.generate_uuid()
        self.scrub_id = dpg.generate_uuid()
        self.info_id = dpg.generate_uuid()
        self.play_id = dpg.generate_uuid()

        self.group_batch_id = dpg.generate_uuid()
        self.batch_start_id = dpg.generate_uuid()
        self.batch_end_id = dpg.generate_uuid()
        self.batch_step_id = dpg.generate_uuid()
        self.batch_btn_id = dpg.generate_uuid()

        # 1. OUTPUT (Top)
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Stream Out")

        # 2. FILE LOAD
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Video Source:")
            dpg.add_input_text(default_value="my_video.mp4", width=150, tag=self.path_id)
            dpg.add_button(label="Load Video", callback=self.load_video)
            dpg.add_separator()
            dpg.add_combo(["Single Frame Test", "Batch Processing"], default_value="Single Frame Test", width=150, callback=self.toggle_mode)

        # 3. PLAY & SCRUB
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_checkbox(label="PLAY VIDEO", tag=self.play_id)
            dpg.add_slider_int(label="Frame", default_value=0, max_value=100, width=120, tag=self.scrub_id)
            dpg.add_text("No Video Loaded", tag=self.info_id)

        # 4. BATCH SETTINGS (FIXED NESTING)
        # We create a Shelf (Attribute) FIRST...
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            # ...THEN we put the hidden box (Group) on the shelf.
            with dpg.group(tag=self.group_batch_id, show=False):
                dpg.add_separator()
                dpg.add_text("--- BATCH SETTINGS ---")
                dpg.add_input_int(label="Start Frame", default_value=0, width=100, tag=self.batch_start_id)
                dpg.add_input_int(label="End Frame", default_value=100, width=100, tag=self.batch_end_id)
                dpg.add_input_int(label="Step", default_value=1, min_value=1, width=100, tag=self.batch_step_id)
                dpg.add_button(label="RUN BATCH >", tag=self.batch_btn_id)

        self.cap = None
        self.total_frames = 0

    def toggle_mode(self, sender, mode_name):
        if dpg.does_item_exist(self.group_batch_id):
            if mode_name == "Batch Processing":
                dpg.configure_item(self.group_batch_id, show=True)
            else:
                dpg.configure_item(self.group_batch_id, show=False)

    def load_video(self, sender, data):
        path = dpg.get_value(self.path_id)
        self.cap = cv2.VideoCapture(str(path))
        
        if self.cap.isOpened():
            f_count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.total_frames = int(f_count)
            if self.total_frames > 0:
                dpg.configure_item(self.scrub_id, max_value=self.total_frames-1)
                if dpg.does_item_exist(self.batch_end_id):
                    dpg.set_value(self.batch_end_id, int(self.total_frames-1))
                dpg.set_value(self.info_id, f"Loaded: {self.total_frames} Frames")
        else:
            dpg.set_value(self.info_id, "Error: Check Path")
            self.cap = None

    def advance_frame(self):
        if self.cap and dpg.get_value(self.play_id):
            current = dpg.get_value(self.scrub_id)
            next_frame = current + 1
            if next_frame >= self.total_frames:
                next_frame = 0 
            dpg.set_value(self.scrub_id, next_frame)
            return True
        return False

    def get_frame(self, force_frame=None):
        if self.cap is None or not self.cap.isOpened(): return None
        
        if force_frame is not None:
            target = int(force_frame)
            dpg.set_value(self.scrub_id, target)
        else:
            target = dpg.get_value(self.scrub_id)
            
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = self.cap.read()
        if not ret: return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb.astype(np.float32) / 255.0

# --- IMAGE SEQUENCE LOADER ---
class ImageSequenceNode(BaseNode):
    """
    Image Sequence Loader
    ---------------------
    Loads a folder of images (JPG/PNG) as a sequence you can scrub or play.

    LOADING IMAGES
      Click "Browse Folder..." — a folder picker opens.  Navigate to the
      folder containing your images and confirm.  The node reads all JPG/PNG
      files and sorts them alphabetically.

    SCRUBBING
      Drag the Index slider to step through frames manually.

    PLAYBACK
      Tick "PLAY" to advance frames automatically.
      Use the Rate control to set how fast:
        0.5/sec — one frame every two seconds (good for heavy processing)
        1/sec   — one frame per second
        2/sec   — two per second
        5/sec   — five per second
        10/sec  — ten per second (light processing only)
      Loop — wraps back to frame 0 when it reaches the end.

    BATCH EXPORT
      Set Start / End / Step and use a Studio Hub or Image Exporter
      downstream to save every frame automatically.
    """

    # Maps the combo label → seconds between advances (0 = no delay)
    _RATE_MAP = {
        "0.5 / sec  (slow)": 2.0,
        "1 / sec":           1.0,
        "2 / sec":           0.5,
        "5 / sec":           0.2,
        "10 / sec  (fast)":  0.1,
        "MAX (every frame)": 0.0,
    }

    def build_ui(self):
        self.output_id      = dpg.generate_uuid()
        self.scrub_id       = dpg.generate_uuid()
        self.info_id        = dpg.generate_uuid()
        self.play_id        = dpg.generate_uuid()
        self.rate_id        = dpg.generate_uuid()
        self.loop_id        = dpg.generate_uuid()
        self.dialog_tag     = dpg.generate_uuid()
        self.folder_path_id = dpg.generate_uuid()

        # Batch controls (mirroring VideoLoaderNode)
        self.batch_start_id  = dpg.generate_uuid()
        self.batch_end_id    = dpg.generate_uuid()
        self.batch_step_id   = dpg.generate_uuid()
        self.batch_btn_id    = dpg.generate_uuid()
        self.reset_loop_id   = dpg.generate_uuid()
        self.loop_count_id   = dpg.generate_uuid()
        self.loop_status_id  = dpg.generate_uuid()

        # Parameter step on loop
        self.param_step_toggle_id = dpg.generate_uuid()
        self.param_node_id        = dpg.generate_uuid()
        self.param_label_id       = dpg.generate_uuid()
        self.param_start_id       = dpg.generate_uuid()
        self.param_step_id        = dpg.generate_uuid()
        self.param_status_id      = dpg.generate_uuid()

        # Set by app.py so reset-on-loop can reach all nodes
        self._node_getter = None
        self._loops_done  = 0
        self._param_current = None   # tracks current param value across loops

        # OUTPUT PIN
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Sequence Out")

        # FOLDER PICKER — button only, no text box to fight with
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Image Sequence")
            dpg.add_button(label="Browse Folder...", callback=self._open_dialog)
            dpg.add_text("No folder loaded", tag=self.info_id)
            dpg.add_separator()

        # SCRUB + PLAYBACK
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_int(label="Index", default_value=0, max_value=0,
                               width=150, tag=self.scrub_id)
            dpg.add_checkbox(label="PLAY", tag=self.play_id)
            dpg.add_combo(
                list(self._RATE_MAP.keys()),
                default_value="1 / sec",
                width=150, tag=self.rate_id
            )
            dpg.add_checkbox(label="Loop", default_value=True, tag=self.loop_id)
            dpg.add_checkbox(label="Reset Accumulators on Loop", default_value=False, tag=self.reset_loop_id)
            dpg.add_slider_int(label="Loop Count (0=∞)", default_value=0,
                               min_value=0, max_value=20, width=120, tag=self.loop_count_id)
            dpg.add_text("", tag=self.loop_status_id)
            dpg.add_separator()
            dpg.add_checkbox(label="Step Param on Loop", default_value=False,
                             tag=self.param_step_toggle_id)
            dpg.add_input_text(label="Node", default_value="",
                               width=130, tag=self.param_node_id,
                               hint="node label")
            dpg.add_input_text(label="Param", default_value="",
                               width=130, tag=self.param_label_id,
                               hint="slider label")
            dpg.add_input_float(label="Start", default_value=0.0,
                                width=100, tag=self.param_start_id)
            dpg.add_input_float(label="Step", default_value=0.05,
                                width=100, tag=self.param_step_id)
            dpg.add_text("", tag=self.param_status_id)

        # BATCH CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_separator()
            dpg.add_text("--- BATCH ---")
            dpg.add_input_int(label="Start", default_value=0,   width=100, tag=self.batch_start_id)
            dpg.add_input_int(label="End",   default_value=100, width=100, tag=self.batch_end_id)
            dpg.add_input_int(label="Step",  default_value=1, min_value=1, width=100, tag=self.batch_step_id)
            dpg.add_button(label="RUN BATCH >", tag=self.batch_btn_id)

        # Hidden text field — stores the folder path so the session manager
        # can save and restore it.  Width=1, show=False keeps it invisible.
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_input_text(
                label="Folder Path",
                default_value="",
                width=1,
                show=False,
                tag=self.folder_path_id
            )

        # Folder picker dialog (hidden until Browse is clicked)
        with dpg.file_dialog(
            directory_selector=True,
            show=False,
            callback=self._on_folder_selected,
            tag=self.dialog_tag,
            width=520, height=400
        ):
            pass  # directory_selector needs no file extensions

        self.image_files   = []
        self._last_advance = 0.0   # timestamp of last auto-advance

    # ------------------------------------------------------------------
    # Folder picker

    def _open_dialog(self, sender=None, data=None):
        dpg.show_item(self.dialog_tag)

    def _on_folder_selected(self, sender, app_data):
        """Called when the user confirms a folder in the dialog."""
        folder = app_data.get("file_path_name", "")
        if folder:
            self._load_folder(folder)

    def _load_folder(self, folder):
        types = ('*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff')
        self.image_files = []
        for t in types:
            self.image_files.extend(glob.glob(os.path.join(folder, t)))
        self.image_files.sort()

        count = len(self.image_files)
        if count > 0:
            dpg.configure_item(self.scrub_id, max_value=count - 1)
            dpg.set_value(self.scrub_id, 0)
            dpg.set_value(self.batch_end_id, count - 1)
            name = os.path.basename(folder.rstrip("/\\")) or folder
            dpg.set_value(self.info_id, f"{name}  ({count} images)")
            # Persist the path so the session manager can save & restore it
            dpg.set_value(self.folder_path_id, folder)
        else:
            dpg.set_value(self.info_id, "No images found in folder")

    # ------------------------------------------------------------------
    # Playback — called every frame by app.py main loop

    def _maybe_restore_folder(self):
        """If image_files is empty but the session saved a folder path, reload it."""
        if not self.image_files:
            saved = dpg.get_value(self.folder_path_id)
            if saved:
                self._load_folder(saved)

    def advance_frame(self):
        """Advance one frame if PLAY is on and enough time has passed.
        Respects Start/End batch range — PLAY stays within those bounds.
        Returns True if the frame actually changed (triggers a pipeline run)."""
        self._maybe_restore_folder()
        if not self.image_files:
            return False
        if not dpg.get_value(self.play_id):
            self._loops_done = 0
            self._param_current = None
            dpg.set_value(self.loop_status_id, "")
            return False

        rate_label = dpg.get_value(self.rate_id)
        interval   = self._RATE_MAP.get(rate_label, 1.0)

        now = time.time()
        if now - self._last_advance < interval:
            return False   # not yet time for the next frame

        # Clamp play range to Start/End — same values the batch button uses
        last_idx  = len(self.image_files) - 1
        range_end = min(int(dpg.get_value(self.batch_end_id)),   last_idx)
        range_start = min(int(dpg.get_value(self.batch_start_id)), range_end)

        current  = dpg.get_value(self.scrub_id)
        next_idx = current + 1

        if next_idx > range_end:
            loop_on    = dpg.get_value(self.loop_id)
            reset_on   = dpg.get_value(self.reset_loop_id)
            loop_count = dpg.get_value(self.loop_count_id)
            if loop_on:
                self._loops_done += 1
                # Step the parameter before checking if we're done
                if dpg.get_value(self.param_step_toggle_id):
                    self._step_param()
                if loop_count > 0 and self._loops_done >= loop_count:
                    # Hit the target number of loops — stop
                    dpg.set_value(self.play_id, False)
                    dpg.set_value(self.loop_status_id, f"Done — {self._loops_done} loops")
                    self._loops_done = 0
                    self._param_current = None
                    return False
                next_idx = range_start
                dpg.set_value(self.loop_status_id,
                              f"Loop {self._loops_done}" +
                              (f" / {loop_count}" if loop_count > 0 else ""))
                if reset_on:
                    self._reset_all_accumulators()
            else:
                dpg.set_value(self.play_id, False)   # stop at End
                return False

        dpg.set_value(self.scrub_id, next_idx)
        self._last_advance = now
        return True

    # ------------------------------------------------------------------
    # Parameter step on loop completion

    def _step_param(self):
        """Nudge the target parameter by Step amount each time a loop completes."""
        if self._node_getter is None:
            return
        node_label  = dpg.get_value(self.param_node_id).strip()
        param_label = dpg.get_value(self.param_label_id).strip()
        step        = dpg.get_value(self.param_step_id)
        start       = dpg.get_value(self.param_start_id)

        if not node_label or not param_label:
            dpg.set_value(self.param_status_id, "Set Node + Param labels")
            return

        # On first loop set to start value, then step each subsequent loop
        if self._param_current is None:
            self._param_current = start
        else:
            self._param_current += step

        # Find the widget in the target node
        widget = self._find_widget_by_label(node_label, param_label)
        if widget is None:
            dpg.set_value(self.param_status_id, f"Not found: {node_label} / {param_label}")
            return

        dpg.set_value(widget, float(self._param_current))
        dpg.set_value(self.param_status_id, f"{param_label} = {self._param_current:.4f}")

    def _find_widget_by_label(self, node_label, param_label):
        """Search all nodes for one matching node_label, then scan its children
        for a widget matching param_label. Returns the widget tag or None."""
        all_nodes = self._node_getter()
        target = None
        for n in all_nodes:
            try:
                if dpg.get_item_label(n.node_id) == node_label:
                    target = n
                    break
            except Exception:
                continue
        if target is None:
            return None
        return self._scan_children(target.node_id, param_label)

    def _scan_children(self, parent_id, label):
        """Recursively scan children of parent_id for a widget with the given label."""
        children = dpg.get_item_children(parent_id, slot=1)
        if not children:
            return None
        for item in children:
            try:
                if dpg.get_item_label(item) == label and dpg.get_value(item) is not None:
                    return item
            except Exception:
                pass
            found = self._scan_children(item, label)
            if found is not None:
                return found
        return None

    # ------------------------------------------------------------------
    # Reset all accumulator nodes in the pipeline

    def _reset_all_accumulators(self):
        if self._node_getter is None:
            return
        all_nodes = self._node_getter()
        for n in all_nodes:
            if hasattr(n, 'reset') and callable(n.reset):
                try:
                    n.reset()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Frame access — used by both live play and batch runs

    def get_frame(self, force_frame=None):
        self._maybe_restore_folder()
        if not self.image_files:
            return None

        if force_frame is not None:
            idx = int(force_frame)
            dpg.set_value(self.scrub_id, idx)
        else:
            idx = dpg.get_value(self.scrub_id)

        idx = max(0, min(idx, len(self.image_files) - 1))

        frame = cv2.imread(self.image_files[idx])
        if frame is None:
            return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb.astype(np.float32) / 255.0