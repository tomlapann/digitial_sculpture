import dearpygui.dearpygui as dpg
import numpy as np
import cv2
import os
import json
import re
import time
from ..base import BaseNode

class PlyWriterNode(BaseNode):
    """
    PLY Writer
    ----------
    Saves 3D point cloud geometry to disk.  Accepts plain (X Y Z) or
    colored (X Y Z R G B) geometry from the Image→Point Cloud node.

    TWO MODES — choose with the "Accumulate All Frames" checkbox:

    Per-Frame (default, unchecked):
      Writes one PLY file per batch frame into a dedicated sub-folder.
      Good for inspecting individual frames or loading into an animator.

    Accumulate (checked):
      Collects every frame's points into memory and writes ONE PLY when
      the batch finishes (or when "Save Accumulated" is clicked).
      Z encodes time — each frame's points sit at Z = frame_index × Z Spacing.
      This is the best mode for building a full temporal point cloud stack
      for surface reconstruction.

    PARAMETERS:
      Result Name          — base name for the output file(s).
      Z Spacing            — (Accumulate mode) pixels between frame layers.
                             Higher = more depth spread over the stack.
      Accumulate All Frames — switches between per-frame and accumulate modes.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.status_id  = dpg.generate_uuid()
        self.name_id    = dpg.generate_uuid()
        self.auto_id    = dpg.generate_uuid()
        self.accum_id    = dpg.generate_uuid()
        self.zspace_id   = dpg.generate_uuid()
        self.count_id    = dpg.generate_uuid()
        self.frames_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Geometry In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("PLY Writer")
            dpg.add_separator()
            dpg.add_input_text(
                label="Result Name", default_value="scan_01",
                width=130, tag=self.name_id
            )
            dpg.add_checkbox(
                label="Batch Enabled", default_value=True,
                tag=self.auto_id
            )
            dpg.add_separator()
            dpg.add_checkbox(
                label="Accumulate All Frames", default_value=False,
                tag=self.accum_id
            )
            dpg.add_text("  ^ one PLY for full batch (Z = time)", color=[120, 120, 120, 200])
            dpg.add_slider_float(
                label="Z Spacing", default_value=4.0,
                min_value=0.1, max_value=50.0,
                width=130, tag=self.zspace_id
            )
            dpg.add_separator()
            dpg.add_button(label="Save Single Frame",  callback=self._save_manual)
            dpg.add_button(label="Save Accumulated",   callback=self._save_accumulated_manual)
            dpg.add_button(label="Clear Buffer",       callback=self._clear_buffer)
            dpg.add_text("Frames: 0", tag=self.frames_id, color=[180, 220, 180, 200])
            dpg.add_text("Points: —", tag=self.count_id,  color=[180, 220, 180, 200])
            dpg.add_text("Waiting...", tag=self.status_id)

        # Internal state
        self.current_geometry = None
        self.batch_folder     = None
        self._accum_chunks    = []   # list of shifted geometry arrays per frame

    def process(self, geometry_data, frame_index=None):
        self.current_geometry = geometry_data

        if geometry_data is None:
            return

        if dpg.get_value(self.accum_id):
            # Accumulate mode — works during PLAY and during RUN BATCH.
            # During batch: frame_index is the real video frame number (used as Z).
            # During play:  frame_index is None, so we use the buffer length as Z
            #               so each new play-tick adds a new layer at the next depth.
            z_idx = frame_index if frame_index is not None else len(self._accum_chunks)
            self._accumulate_frame(geometry_data, z_idx)
        else:
            # Per-frame save — only runs during RUN BATCH with Batch Enabled checked
            if frame_index is None or not dpg.get_value(self.auto_id):
                return
            self._save_per_frame(geometry_data, frame_index)

    def _save_manual(self, s=None, d=None):
        self._write_ply(self.current_geometry, frame_num=None)

    def _save_accumulated_manual(self, s=None, d=None):
        self._flush_accumulated()

    def _clear_buffer(self, s=None, d=None):
        self._accum_chunks = []
        self.batch_folder  = None
        dpg.set_value(self.frames_id, "Frames: 0")
        dpg.set_value(self.count_id,  "Points: —")
        dpg.set_value(self.status_id, "Buffer cleared")

    # ------------------------------------------------------------------
    # Per-frame mode
    # ------------------------------------------------------------------

    def _save_per_frame(self, geo, frame_index):
        """Write one PLY per frame into a sub-folder."""
        name = dpg.get_value(self.name_id)
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if self.batch_folder is None:
            self.batch_folder = os.path.join(base, "output_data", "geometry", f"{name}_batch")
            os.makedirs(self.batch_folder, exist_ok=True)
        path = os.path.join(self.batch_folder, f"{name}_{frame_index:04d}.ply")
        self._write_ply(geo, path=path)
        dpg.set_value(self.status_id, f"Frame {frame_index} saved")

    # ------------------------------------------------------------------
    # Accumulate mode
    # ------------------------------------------------------------------

    def _accumulate_frame(self, geo, frame_index):
        """
        Shift this frame's Z coordinates by frame_index × Z Spacing so
        each frame sits at a unique depth, then append to the buffer.
        """
        if len(geo) == 0:
            return

        z_spacing = dpg.get_value(self.zspace_id)
        shifted   = geo.copy().astype(np.float32)
        # Z is column index 2; add per-frame offset so time = depth
        shifted[:, 2] = shifted[:, 2] + frame_index * z_spacing

        self._accum_chunks.append(shifted)

        n_frames = len(self._accum_chunks)
        total    = sum(len(c) for c in self._accum_chunks)
        dpg.set_value(self.frames_id, f"Frames: {n_frames}")
        dpg.set_value(self.count_id,  f"Points: {total:,}")
        dpg.set_value(self.status_id, f"Collecting… frame {frame_index}")

    def _flush_accumulated(self):
        """Concatenate all collected chunks and write one PLY."""
        if not self._accum_chunks:
            dpg.set_value(self.status_id, "Nothing accumulated yet")
            return

        combined  = np.vstack(self._accum_chunks)
        name      = dpg.get_value(self.name_id)
        base      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder    = os.path.join(base, "output_data", "geometry")
        os.makedirs(folder, exist_ok=True)
        path      = os.path.join(folder, f"{name}_accum.ply")

        self._write_ply(combined, path=path)
        n_frames = len(self._accum_chunks)
        dpg.set_value(self.frames_id, f"Frames: {n_frames} (saved)")
        dpg.set_value(self.count_id,  f"Points: {len(combined):,}")
        dpg.set_value(self.status_id, f"Saved: {name}_accum.ply  ({len(combined):,} pts)")
        # Buffer kept intact — click "Clear Buffer" to reset, or start a new batch

    # ------------------------------------------------------------------
    # PLY writer (shared)
    # ------------------------------------------------------------------

    def _write_ply(self, geo, frame_num=None, path=None):
        """Write geometry to a PLY file.

        Column layouts supported:
          (N,3)  X Y Z
          (N,4)  X Y Z A             plain + alpha
          (N,6)  X Y Z R G B
          (N,7)  X Y Z R G B A       full RGBA vertex color (Blender reads natively)
        """
        if geo is None:
            return

        try:
            if path is None:
                name   = dpg.get_value(self.name_id)
                base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                folder = os.path.join(base, "output_data", "geometry")
                os.makedirs(folder, exist_ok=True)
                path   = os.path.join(folder, f"{name}_single.ply")
                self.batch_folder = None

            ncols = geo.shape[1] if geo.ndim == 2 else 3

            if ncols == 7:
                header = (
                    f"ply\nformat ascii 1.0\n"
                    f"element vertex {len(geo)}\n"
                    f"property float x\nproperty float y\nproperty float z\n"
                    f"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    f"property float alpha\n"
                    f"end_header\n"
                )
                fmt = "%.3f %.3f %.3f %d %d %d %.4f"
            elif ncols == 6:
                header = (
                    f"ply\nformat ascii 1.0\n"
                    f"element vertex {len(geo)}\n"
                    f"property float x\nproperty float y\nproperty float z\n"
                    f"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    f"end_header\n"
                )
                fmt = "%.3f %.3f %.3f %d %d %d"
            elif ncols == 4:
                header = (
                    f"ply\nformat ascii 1.0\n"
                    f"element vertex {len(geo)}\n"
                    f"property float x\nproperty float y\nproperty float z\n"
                    f"property float alpha\n"
                    f"end_header\n"
                )
                fmt = "%.3f %.3f %.3f %.4f"
            else:
                header = (
                    f"ply\nformat ascii 1.0\n"
                    f"element vertex {len(geo)}\n"
                    f"property float x\nproperty float y\nproperty float z\n"
                    f"end_header\n"
                )
                fmt = "%.3f %.3f %.3f"

            with open(path, "w") as f:
                f.write(header)
                np.savetxt(f, geo, fmt=fmt)

            dpg.set_value(self.status_id, f"Saved: {os.path.basename(path)}")

        except Exception as e:
            dpg.set_value(self.status_id, f"Error: {e}")
            print(f"PlyWriter error: {e}")


class ImageExporterNode(BaseNode):
    """
    Image Exporter
    --------------
    Saves the processed image to disk at full resolution.
    Supports three workflows:

    SINGLE FRAME
      Click "Save Frame" any time to write the current image to
      output_data/images/<name>_single.png (or .jpg).

    SEQUENCE (works with VideoLoader Batch mode)
      1. Enable the "Batch Enabled" checkbox.
      2. Set up your VideoLoader in Batch Processing mode.
      3. Click "RUN BATCH >" on the VideoLoader.
      Each frame is saved as output_data/images/<name>_seq/<name>_0001.png
      The numbered sequence can be re-loaded with the Image Sequence node
      or brought into any video editor (Premiere, DaVinci, etc.).
      To convert to video with ffmpeg (free tool):
        ffmpeg -framerate 24 -i name_%04d.png output.mp4

    CHECKPOINT  (image + workspace settings together)
      Click "Save Checkpoint" to save the current frame AND a copy of
      your workspace settings into output_data/checkpoints/<name>_<timestamp>/.
      Open the folder later to see exactly which settings made that result.
      Reload the settings via System > Load Workspace in the menu.

    FORMAT OPTIONS
      PNG  — lossless, best quality, larger files.
      JPG  — smaller files; use the Quality slider to balance size vs detail.
    """

    def build_ui(self):
        # --- Pin IDs ---
        self.input_id = dpg.generate_uuid()

        # --- Widget IDs ---
        self.name_id        = dpg.generate_uuid()
        self.subfolder_id   = dpg.generate_uuid()
        self.format_id      = dpg.generate_uuid()
        self.quality_id     = dpg.generate_uuid()
        self.batch_id       = dpg.generate_uuid()
        self.save_from_id   = dpg.generate_uuid()
        self.save_btn_id    = dpg.generate_uuid()
        self.chk_btn_id     = dpg.generate_uuid()
        self.status_id      = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Image Exporter")
            dpg.add_separator()

            dpg.add_input_text(
                label="Output Subfolder", default_value="",
                width=130, tag=self.subfolder_id,
                hint="e.g. coral_research"
            )
            dpg.add_input_text(
                label="Name", default_value="result_01",
                width=130, tag=self.name_id
            )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Clear Name", callback=lambda: dpg.set_value(self.name_id, ""))
                dpg.add_button(label="+1", width=30, callback=self._increment_name)
            dpg.add_combo(
                ["PNG", "JPG"], default_value="PNG",
                width=80, tag=self.format_id,
                callback=self._toggle_quality
            )
            dpg.add_slider_int(
                label="JPG Quality", default_value=95,
                min_value=1, max_value=100,
                width=130, tag=self.quality_id,
                show=False          # hidden until JPG is selected
            )
            dpg.add_separator()
            dpg.add_checkbox(label="Batch Enabled", default_value=True, tag=self.batch_id)
            dpg.add_input_int(
                label="Save From Frame", default_value=0, min_value=0,
                width=100, tag=self.save_from_id
            )
            dpg.add_button(label="Save Frame",      tag=self.save_btn_id, callback=self._save_single)
            dpg.add_button(label="Save Checkpoint", tag=self.chk_btn_id,  callback=self._save_checkpoint)
            dpg.add_text("Waiting...", tag=self.status_id)

        # Internal state
        self._current_image = None
        self._seq_folder    = None   # reused across frames in a batch run
        # Set by app.py after spawning so checkpoint can write workspace JSON
        self._session_getter = None  # callable → (nodes, active_links)

    # ------------------------------------------------------------------
    # UI callback
    # ------------------------------------------------------------------

    def _toggle_quality(self, sender, value):
        """Show the quality slider only when JPG is selected."""
        dpg.configure_item(self.quality_id, show=(value == "JPG"))

    def _increment_name(self, sender=None, data=None):
        """Bump the trailing number in Name so test1 -> test2 -> test3
        without retyping. Adds "_1" if there's no trailing number yet."""
        current = dpg.get_value(self.name_id)
        match = re.search(r'(\d+)$', current)
        if match:
            num_str  = match.group(1)
            new_num  = str(int(num_str) + 1).zfill(len(num_str))
            new_name = current[:match.start()] + new_num
        else:
            new_name = f"{current}_1"
        dpg.set_value(self.name_id, new_name)

    def _resolve_folder(self, base, category):
        """Build the output path, inserting the user's subfolder name
        (if set) so different research runs don't land in the same folder."""
        subfolder = dpg.get_value(self.subfolder_id).strip()
        if subfolder:
            return os.path.join(base, "output_data", category, subfolder)
        return os.path.join(base, "output_data", category)

    # ------------------------------------------------------------------
    # Pipeline interface — called every tick by run_pipeline()
    # ------------------------------------------------------------------

    def process(self, image_data, frame_index=None):
        """
        Store the incoming image.
        If a batch is running and Batch Enabled is checked, auto-save
        the frame to the sequence folder.
        Wrapped in try/except so any failure here cannot silently
        kill the rest of the pipeline.
        """
        try:
            self._current_image = image_data
            if frame_index is not None and dpg.get_value(self.batch_id):
                save_from = dpg.get_value(self.save_from_id)
                if frame_index >= save_from:
                    self._write_to_disk(frame_index)
        except Exception:
            import traceback
            print("--- IMAGE EXPORTER ERROR ---")
            traceback.print_exc()

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------

    def _save_single(self, sender=None, data=None):
        """Save the current frame and a companion workspace JSON so the
        node setup that made it is never lost."""
        self._seq_folder = None   # force single-file naming
        self._write_to_disk(None)

        # Also save a companion workspace JSON next to the image
        if self._session_getter is not None:
            try:
                from ..session import SessionManager
                name = dpg.get_value(self.name_id)
                base = os.path.dirname(
                           os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                folder    = self._resolve_folder(base, "images")
                os.makedirs(folder, exist_ok=True)
                json_path = os.path.join(folder, f"{name}_single_settings.json")
                nodes, active_links = self._session_getter()
                SessionManager().save_session(json_path, nodes, active_links)
                dpg.set_value(self.status_id, f"Saved + settings JSON")
                print(f"Settings JSON → {json_path}")
            except Exception as e:
                print(f"ImageExporter: could not save companion JSON: {e}")

        try:
            import __main__
            if hasattr(__main__, 'smart_refresh'):
                __main__.smart_refresh()
        except Exception:
            pass

    def _save_checkpoint(self, sender=None, data=None):
        """
        Save the current image AND a workspace JSON into a timestamped
        checkpoint folder so the result and its settings stay together.
        """
        if self._current_image is None:
            dpg.set_value(self.status_id, "No image to save")
            return

        try:
            name      = dpg.get_value(self.name_id)
            fmt       = dpg.get_value(self.format_id)
            stamp     = int(time.time())
            base      = os.path.dirname(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            folder    = os.path.join(self._resolve_folder(base, "checkpoints"),
                                     f"{name}_{stamp}")
            os.makedirs(folder, exist_ok=True)

            # 1. Save the image
            ext = ".png" if fmt == "PNG" else ".jpg"
            img_path = os.path.join(folder, f"{name}{ext}")
            self._write_image(self._current_image, img_path, fmt)

            # 2. Save workspace settings (if app.py wired up the getter)
            if self._session_getter is not None:
                from ..session import SessionManager
                nodes, active_links = self._session_getter()
                mgr = SessionManager()
                mgr.save_session(os.path.join(folder, "workspace.json"),
                                 nodes, active_links)
                dpg.set_value(self.status_id, f"Checkpoint saved")
            else:
                dpg.set_value(self.status_id, f"Image saved (no session)")

            print(f"Checkpoint → {folder}")

        except Exception as e:
            print(f"Checkpoint error: {e}")
            dpg.set_value(self.status_id, "Error — see terminal")

        # Keep the viewer live after saving.
        try:
            import __main__
            if hasattr(__main__, 'smart_refresh'):
                __main__.smart_refresh()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Core write logic
    # ------------------------------------------------------------------

    def _write_to_disk(self, frame_num):
        """Write the current image either as a single file or a sequence frame."""
        if self._current_image is None:
            return
        try:
            name = dpg.get_value(self.name_id)
            fmt  = dpg.get_value(self.format_id)
            ext  = ".png" if fmt == "PNG" else ".jpg"
            base = os.path.dirname(
                       os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

            if frame_num is not None:
                # SEQUENCE MODE — numbered files inside a dedicated folder
                if self._seq_folder is None:
                    stamp = int(time.time())
                    self._seq_folder = os.path.join(
                        self._resolve_folder(base, "images"), f"{name}_{stamp}_seq")
                    os.makedirs(self._seq_folder, exist_ok=True)
                    print(f"ImageExporter: saving batch to → {self._seq_folder}")
                filename = f"{name}_{frame_num:04d}{ext}"
                path = os.path.join(self._seq_folder, filename)
            else:
                # SINGLE FRAME MODE
                folder = self._resolve_folder(base, "images")
                os.makedirs(folder, exist_ok=True)
                filename = f"{name}_single{ext}"
                path = os.path.join(folder, filename)
                self._seq_folder = None   # reset so next batch gets a fresh folder

            self._write_image(self._current_image, path, fmt)
            dpg.set_value(self.status_id, f"Saved: {filename}")

        except Exception as e:
            print(f"ImageExporter error: {e}")
            dpg.set_value(self.status_id, "Error — see terminal")

    def _write_image(self, img_array, path, fmt):
        """
        Convert float32 RGB (0-1) → uint8 BGR and write to disk.
        OpenCV's imwrite expects BGR channel order.
        """
        uint8 = (np.clip(img_array, 0.0, 1.0) * 255).astype(np.uint8)

        # Handle grayscale (H, W) or RGB (H, W, 3)
        if uint8.ndim == 2:
            bgr = uint8
        else:
            bgr = uint8[:, :, ::-1]   # RGB → BGR

        if fmt == "JPG":
            quality = dpg.get_value(self.quality_id)
            cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        else:
            cv2.imwrite(path, bgr)


class NormalPlyExporterNode(BaseNode):
    """
    Normal PLY Exporter
    -------------------
    Converts a processed image into a point cloud with baked surface normals,
    ready for Poisson surface reconstruction in MeshLab or Open3D.

    Each pixel above the threshold becomes a 3D point:
      x, y  = pixel position (normalised 0-1)
      z     = pixel brightness × Z Scale
      r,g,b = original pixel color

    TWO NORMAL MODES:

      FROM SHAPE (CENTROID)  ← recommended for blob/cell images
        Labels each connected bright region as one blob.  The outward normal
        at each pixel = direction from that blob's centroid to the pixel.
        Works correctly for any shape — open or closed rings, irregular blobs.
        Use this with TemporalColorMap, Bilateral Filter, or any image where
        bright rings form the surface of cell-like shapes.

      FROM BRIGHTNESS GRADIENT
        Treats brightness as a height map (bright = tall) and computes
        slope at each pixel via Sobel.  Best for smooth grayscale images
        where the shape is a dome or hill, not a ring.

    PARAMETERS:
      Threshold   — pixels below this are ignored.  Raise until only the
                    bright rim is selected.
      Z Scale     — scales brightness to set the height range in pixels.
                    Coordinates are in image pixels so XY and Z match.
      NZ Weight   — how much the normal tilts upward (0 = walls face sideways,
                    1 = surface faces up).  Start around 0.3.
      Downsample  — 1 = every pixel, 2 = every 2nd, etc.

    WORKFLOW (MeshLab Poisson):
      1. Connect your processed image → Normal PLY Exporter.
      2. Raise Threshold until only the bright rim pixels are selected.
      3. Click Save Single.
      4. Open in MeshLab → Filters → Remeshing →
         Surface Reconstruction: Screened Poisson.

    OUTPUT:  output_data/geometry/<name>_normals.ply
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.name_id    = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.zscale_id  = dpg.generate_uuid()
        self.nzwt_id    = dpg.generate_uuid()
        self.down_id    = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.batch_id   = dpg.generate_uuid()
        self.save_id    = dpg.generate_uuid()
        self.status_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Normal PLY Exporter")
            dpg.add_separator()
            dpg.add_input_text(
                label="Name", default_value="normals_01",
                width=130, tag=self.name_id
            )
            dpg.add_slider_float(
                label="Threshold",
                default_value=0.15,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_float(
                label="Z Scale",
                default_value=200.0,
                min_value=1.0, max_value=2000.0,
                width=140, tag=self.zscale_id
            )
            dpg.add_slider_float(
                label="NZ Weight",
                default_value=0.3,
                min_value=0.0, max_value=2.0,
                width=140, tag=self.nzwt_id
            )
            dpg.add_slider_int(
                label="Downsample",
                default_value=2,
                min_value=1, max_value=8,
                width=140, tag=self.down_id
            )
            dpg.add_combo(
                ["From Contour (SDF)", "From Brightness Gradient"],
                default_value="From Contour (SDF)",
                width=190, tag=self.mode_id
            )
            dpg.add_separator()
            dpg.add_checkbox(label="Batch Enabled", default_value=True, tag=self.batch_id)
            dpg.add_button(label="Save Single", tag=self.save_id, callback=self._save_single)
            dpg.add_text("Waiting...", tag=self.status_id)

        self._current_image = None
        self._batch_folder  = None

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def process(self, image_data, frame_index=None):
        self._current_image = image_data
        if frame_index is not None and dpg.get_value(self.batch_id):
            self._write_ply(frame_index)

    def _save_single(self, sender=None, data=None):
        self._batch_folder = None
        self._write_ply(None)

    # ------------------------------------------------------------------
    # Core write
    # ------------------------------------------------------------------

    def _write_ply(self, frame_num):
        if self._current_image is None:
            dpg.set_value(self.status_id, "No image connected")
            return
        try:
            img     = np.clip(self._current_image, 0.0, 1.0).astype(np.float32)
            thresh  = dpg.get_value(self.thresh_id)
            z_scale = dpg.get_value(self.zscale_id)
            nz_wt   = dpg.get_value(self.nzwt_id)
            stride  = max(1, dpg.get_value(self.down_id))
            mode    = dpg.get_value(self.mode_id)
            name    = dpg.get_value(self.name_id)

            h, w = img.shape[:2]

            # brightness for point selection and Z height
            brightness = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img

            # compute per-pixel normals across the whole image
            if mode == "From Contour (SDF)":
                nx, ny, nz = self._normals_from_contours(brightness, thresh, nz_wt)
            else:
                nx, ny, nz = self._normals_from_gradient(brightness, nz_wt)

            # select pixels: above threshold on stride grid
            rows = np.arange(0, h, stride)
            cols = np.arange(0, w, stride)
            gc, gr = np.meshgrid(cols, rows)
            gr = gr.ravel(); gc = gc.ravel()
            sel = brightness[gr, gc] > thresh
            ys = gr[sel]; xs = gc[sel]

            if len(xs) == 0:
                dpg.set_value(self.status_id, "No points above threshold")
                return

            # positions in pixel units — XY and Z are now the same scale
            # flip Y so +Y is up in the 3D scene
            px  = xs.astype(np.float32)
            py  = (h - ys).astype(np.float32)
            pz  = brightness[ys, xs] * z_scale
            pnx = nx[ys, xs]
            pny = ny[ys, xs]
            pnz = nz[ys, xs]

            # colors
            if img.ndim == 3:
                r = (img[ys, xs, 0] * 255).astype(np.uint8)
                g = (img[ys, xs, 1] * 255).astype(np.uint8)
                b = (img[ys, xs, 2] * 255).astype(np.uint8)
            else:
                v = (img[ys, xs] * 255).astype(np.uint8)
                r = g = b = v

            # file path
            base    = os.path.dirname(
                          os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            geo_dir = os.path.join(base, "output_data", "geometry")
            os.makedirs(geo_dir, exist_ok=True)

            if frame_num is not None:
                if self._batch_folder is None:
                    self._batch_folder = os.path.join(geo_dir, f"{name}_batch")
                    os.makedirs(self._batch_folder, exist_ok=True)
                filename = f"{name}_{frame_num:04d}.ply"
                path = os.path.join(self._batch_folder, filename)
            else:
                filename = f"{name}_normals.ply"
                path = os.path.join(geo_dir, filename)
                self._batch_folder = None

            n_pts  = len(xs)
            header = (
                f"ply\nformat ascii 1.0\n"
                f"element vertex {n_pts}\n"
                f"property float x\nproperty float y\nproperty float z\n"
                f"property float nx\nproperty float ny\nproperty float nz\n"
                f"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"end_header\n"
            )
            data = np.column_stack([px, py, pz, pnx, pny, pnz,
                                    r.astype(np.float32),
                                    g.astype(np.float32),
                                    b.astype(np.float32)])
            with open(path, "w") as f:
                f.write(header)
                np.savetxt(f, data, fmt="%.4f %.4f %.4f %.4f %.4f %.4f %d %d %d")

            dpg.set_value(self.status_id, f"Saved: {filename} ({n_pts} pts)")
            print(f"NormalPLY → {path}  ({n_pts} pts)")

        except Exception as e:
            import traceback
            traceback.print_exc()
            dpg.set_value(self.status_id, "Error — see terminal")

    # ------------------------------------------------------------------
    # Normal computation
    # ------------------------------------------------------------------

    def _normals_from_contours(self, brightness, thresh, nz_wt):
        """Outward normals via per-contour signed distance field.

        Each detected contour is filled as a solid polygon (no flood fill,
        no gap issues).  The SDF of that filled shape has a gradient that
        points outward at every surface pixel — correct for ANY shape
        including concave blobs where the centroid would fall outside.
        """
        h, w   = brightness.shape
        rim    = (brightness > thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(rim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        nx_map = np.zeros((h, w), dtype=np.float32)
        ny_map = np.zeros((h, w), dtype=np.float32)

        for c in contours:
            if cv2.contourArea(c) < 10:
                continue

            # Fill the contour as a solid polygon — works even if the rim
            # has gaps because drawContours fills by polygon vertices, not flood fill
            filled = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled, [c], -1, 1, -1)   # thickness=-1 = filled

            # Signed distance field of the filled shape:
            #   dist_in  = distance to boundary for pixels INSIDE
            #   dist_out = distance to shape for pixels OUTSIDE
            #   sdf > 0 inside, sdf < 0 outside
            dist_in  = cv2.distanceTransform(filled,     cv2.DIST_L2, 5).astype(np.float32)
            dist_out = cv2.distanceTransform(1 - filled, cv2.DIST_L2, 5).astype(np.float32)
            sdf      = dist_in - dist_out

            sdf_s = cv2.GaussianBlur(sdf, (5, 5), 0)
            gx    = cv2.Sobel(sdf_s, cv2.CV_32F, 1, 0, ksize=3)
            gy    = cv2.Sobel(sdf_s, cv2.CV_32F, 0, 1, ksize=3)

            # Only assign normals to rim pixels that belong to this contour
            blob_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(blob_mask, [c], -1, 1, 4)   # 4px thick rim
            sel = (blob_mask > 0) & (brightness > thresh)

            nx_map[sel] =  gx[sel]
            ny_map[sel] = -gy[sel]   # flip Y to match position coord system

        nz_map = np.full((h, w), nz_wt, dtype=np.float32)
        length = np.sqrt(nx_map**2 + ny_map**2 + nz_map**2) + 1e-8
        return nx_map / length, ny_map / length, nz_map / length

    def _normals_from_gradient(self, brightness, nz_wt):
        """Height-map normals: treat brightness as elevation, Sobel for slope."""
        h_map = (brightness * 255.0).astype(np.float32)
        gx    = cv2.Sobel(h_map, cv2.CV_32F, 1, 0, ksize=3)
        gy    = cv2.Sobel(h_map, cv2.CV_32F, 0, 1, ksize=3)

        nx = -gx
        ny =  gy          # Sobel Y sign already matches flipped-Y positions
        nz =  np.full_like(nx, nz_wt * 8.0)

        length = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-8
        return (nx / length).astype(np.float32), \
               (ny / length).astype(np.float32), \
               (nz / length).astype(np.float32)


class CSVExporterNode(BaseNode):
    """
    CSV Point Exporter
    ------------------
    Exports bright pixels from each frame as x,y,z coordinates into a
    single CSV file.  Feed it a thresholded image sequence and use the
    output CSV to drive point-cloud tools, custom geometry generators,
    or data visualisers.

    HOW IT WORKS:
      For each incoming frame (during a batch):
        • Every pixel whose brightness exceeds the threshold is recorded.
        • x = pixel column, y = pixel row, z = frame_index * Z Multiplier.
      All frames are appended to a single CSV file.

    WORKFLOW:
      1. Connect a thresholded or edge-detected image to the input.
      2. Set a Result Name for the output file.
      3. Run a batch (VideoLoader or ImageSequence batch mode).
         Each frame appends its bright pixels to the CSV automatically.
      4. Click "Close & Finish" when done to flush and close the file.
      5. Find the file in output_data/csv/<name>.csv.

    PARAMETERS:
      Brightness Thresh — 0-1 cutoff; pixels above this are exported.
      Z Multiplier      — scales the z axis per frame (depth spacing).
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.name_id     = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.zmult_id    = dpg.generate_uuid()
        self.batch_id    = dpg.generate_uuid()
        self.finish_id   = dpg.generate_uuid()
        self.status_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("CSV Point Exporter")
            dpg.add_separator()
            dpg.add_input_text(
                label="Name", default_value="points_01",
                width=130, tag=self.name_id
            )
            dpg.add_slider_float(
                label="Brightness Thresh",
                default_value=0.2,   # 50/255 ≈ 0.196 from original
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_float(
                label="Z Multiplier",
                default_value=4.0,
                min_value=0.1, max_value=100.0,
                width=140, tag=self.zmult_id
            )
            dpg.add_separator()
            dpg.add_checkbox(label="Batch Enabled", default_value=True, tag=self.batch_id)
            dpg.add_button(label="Close & Finish", tag=self.finish_id, callback=self._close_file)
            dpg.add_text("Waiting...", tag=self.status_id)

        # Internal state
        self._writer     = None   # open file handle
        self._csv_path   = None
        self._pt_count   = 0

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def process(self, image_data, frame_index=None):
        """
        Called each pipeline tick.  When a batch is running and Batch
        Enabled is checked, bright pixels from this frame are appended
        to the CSV file.
        """
        if image_data is None:
            return
        if frame_index is None or not dpg.get_value(self.batch_id):
            return

        try:
            self._ensure_file_open()
            self._write_frame(image_data, frame_index)
        except Exception:
            import traceback
            print("--- CSV EXPORTER ERROR ---")
            traceback.print_exc()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_file_open(self):
        """Open the CSV file for writing if it isn't already open."""
        if self._writer is not None:
            return
        name   = dpg.get_value(self.name_id)
        base   = os.path.dirname(
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "csv")
        os.makedirs(folder, exist_ok=True)
        self._csv_path = os.path.join(folder, f"{name}.csv")
        self._writer   = open(self._csv_path, "w")
        self._writer.write("x,y,z\n")
        self._pt_count = 0
        dpg.set_value(self.status_id, f"Writing: {name}.csv")

    def _write_frame(self, img, frame_index):
        """Find bright pixels in img and append their x,y,z to the CSV."""
        thresh = dpg.get_value(self.thresh_id)
        zmult  = dpg.get_value(self.zmult_id)

        # Brightness from mean of RGB channels
        if img.ndim == 3:
            brightness = np.mean(img[:, :, :3], axis=2)
        else:
            brightness = img

        ys, xs = np.where(brightness > thresh)
        z_val  = frame_index * zmult

        for x, y in zip(xs, ys):
            self._writer.write(f"{int(x)},{int(y)},{z_val:.2f}\n")

        self._pt_count += len(xs)
        dpg.set_value(self.status_id, f"Frame {frame_index} — {self._pt_count} pts total")

    def _close_file(self, sender=None, data=None):
        """Flush and close the CSV file."""
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
            name = os.path.basename(self._csv_path) if self._csv_path else "file"
            dpg.set_value(self.status_id, f"Done — {name} ({self._pt_count} pts)")
        else:
            dpg.set_value(self.status_id, "No file open")


class ContourMeshExporterNode(BaseNode):
    """
    Contour Mesh Exporter
    ---------------------
    Exports a proper 3D surface mesh by lofting detected edge contours
    through time (Z axis).  Contours are tracked frame-to-frame by
    nearest centroid, phase-aligned, and optionally smoothed before
    lofting — producing clean tubes with no twist or jump artefacts.

    No point cloud remeshing needed.  Exports as OBJ which Blender imports
    with correct face topology and vertex normals already computed.

    WHEN TO USE:
      Static or slow-moving architectural shapes.  Each bubble/shape becomes
      a tube/cylinder that grows through time.  Works best when the same
      shapes are consistently visible across frames.
      For messy irrational temporal paintings, the PLY point cloud path is
      still the right tool — this is the clean complement to that.

    HOW IT WORKS:
      1. Threshold each frame to binary.
      2. Find external contours, sort by area (largest first).
      3. Resample each contour to the same number of points (arc-length).
      4. Store per-frame contour lists + centroids as the batch runs.
      5. At batch end:
           a. Build per-contour tracks across frames (nearest centroid match).
           b. Optionally smooth each track's positions with a rolling average.
           c. Phase-align each ring pair (rotate ring B to minimise twist).
           d. Loft each consecutive pair into a triangle-strip tube segment.
      6. Concatenate all segments and write one OBJ file.

    PARAMETERS:
      Result Name       — base name for the output file.
      Threshold         — brightness cutoff for edge detection.
      Points/Contour    — vertices per ring.  Higher = smoother curves but
                          larger file.  80–200 is a good range.
      Max Contours      — how many contours to track per frame (top N by area).
      Min Contour Area  — ignore fragments smaller than this (px²).
      Z Spacing         — depth (Z units) between consecutive frames.
      Smooth Window     — rolling average half-width in frames (0 = off).
                          2–4 removes jitter without blurring shape.
      Max Gap Fill      — when a bubble vanishes for N or fewer frames,
                          interpolate the missing rings to keep the tube
                          sealed.  0 = no filling.  1–3 covers most blinks.
      Phase Align       — rotate each ring to minimise inter-frame twist.
                          Leave ON unless you need exact vertex positions.
      Batch Enabled     — must be checked for batch auto-export.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.name_id    = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.pts_id     = dpg.generate_uuid()
        self.maxcnt_id  = dpg.generate_uuid()
        self.minarea_id = dpg.generate_uuid()
        self.zspace_id  = dpg.generate_uuid()
        self.smooth_id  = dpg.generate_uuid()
        self.gap_id     = dpg.generate_uuid()
        self.align_id   = dpg.generate_uuid()
        self.batch_id   = dpg.generate_uuid()
        self.frames_id  = dpg.generate_uuid()
        self.status_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edge Mask In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Contour Mesh Exporter")
            dpg.add_separator()
            dpg.add_input_text(
                label="Result Name", default_value="mesh_01",
                width=130, tag=self.name_id
            )
            dpg.add_slider_float(
                label="Threshold", default_value=0.1,
                min_value=0.01, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_int(
                label="Points / Contour", default_value=120,
                min_value=8, max_value=400,
                width=140, tag=self.pts_id
            )
            dpg.add_text("  ^ vertices per ring — higher = smoother", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Max Contours", default_value=20,
                min_value=1, max_value=100,
                width=140, tag=self.maxcnt_id
            )
            dpg.add_slider_int(
                label="Min Contour Area", default_value=200,
                min_value=10, max_value=5000,
                width=140, tag=self.minarea_id
            )
            dpg.add_slider_float(
                label="Z Spacing", default_value=4.0,
                min_value=0.1, max_value=50.0,
                width=140, tag=self.zspace_id
            )
            dpg.add_separator()
            dpg.add_slider_int(
                label="Smooth Window", default_value=2,
                min_value=0, max_value=10,
                width=140, tag=self.smooth_id
            )
            dpg.add_text("  ^ 0=off, 2-4=light, 8+=heavy", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Max Gap Fill", default_value=1,
                min_value=0, max_value=5,
                width=140, tag=self.gap_id
            )
            dpg.add_text("  ^ frames to interpolate across blinks", color=[120, 120, 120, 200])
            dpg.add_checkbox(
                label="Phase Align (fix twist)", default_value=True,
                tag=self.align_id
            )
            dpg.add_separator()
            dpg.add_checkbox(
                label="Batch Enabled", default_value=True,
                tag=self.batch_id
            )
            dpg.add_button(label="Save Mesh Now",  callback=self._flush_mesh_manual)
            dpg.add_button(label="Clear Buffer",   callback=self._clear_buffer)
            dpg.add_text("Frames: 0", tag=self.frames_id, color=[180, 220, 180, 200])
            dpg.add_text("Waiting…",  tag=self.status_id)

        # Internal state — list of (z, [pts_array,...], [centroid,...]) per frame
        self._frame_data = []   # [(z, [pts, ...], [(cx,cy), ...]), ...]

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def process(self, input_image, frame_index=None):
        if input_image is None:
            return

        # Work during PLAY (frame_index=None) and RUN BATCH
        if frame_index is None and not dpg.get_value(self.batch_id):
            return

        # --- Grayscale + threshold ---
        img  = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        gray = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img
        thresh  = dpg.get_value(self.thresh_id)
        binary  = (gray >= thresh).astype(np.uint8) * 255

        min_area = dpg.get_value(self.minarea_id)
        max_cnt  = dpg.get_value(self.maxcnt_id)
        n_pts    = max(4, dpg.get_value(self.pts_id))

        # --- Connected components — works directly with thin edge lines,
        #     no closing or filled shapes needed.
        #     Each bright connected blob → one loft ring.
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

        components = []
        for label in range(1, n_labels):   # label 0 = background
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            ys, xs = np.where(labels == label)
            pts = np.column_stack([xs, ys]).astype(np.float32)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            # Sort pixels by angle from centroid so resampling gives a
            # consistent traversal for any open or closed line shape
            angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
            pts = pts[np.argsort(angles)]
            components.append((area, pts, (cx, cy)))

        # Sort largest first, cap at max_cnt
        components.sort(key=lambda x: x[0], reverse=True)
        components = components[:max_cnt]

        if not components:
            return

        # Resample each component to exactly n_pts evenly-spaced points
        resampled = [self._resample_pts(pts, n_pts) for _area, pts, _c in components]

        # Centroid of each ring (used for cross-frame matching)
        centroids = [cent for _area, _pts, cent in components]

        z = frame_index * dpg.get_value(self.zspace_id) if frame_index is not None \
            else len(self._frame_data) * dpg.get_value(self.zspace_id)

        self._frame_data.append((z, resampled, centroids))

        n_frames = len(self._frame_data)
        dpg.set_value(self.frames_id, f"Frames: {n_frames}")
        dpg.set_value(self.status_id, f"Collecting… frame {frame_index if frame_index is not None else n_frames-1}")

    # ------------------------------------------------------------------
    # Mesh flush
    # ------------------------------------------------------------------

    def _flush_mesh_manual(self, s=None, d=None):
        self._flush_mesh()

    def _clear_buffer(self, s=None, d=None):
        self._frame_data = []
        dpg.set_value(self.frames_id, "Frames: 0")
        dpg.set_value(self.status_id, "Buffer cleared")

    def _flush_mesh(self):
        if len(self._frame_data) < 2:
            dpg.set_value(self.status_id, "Need ≥ 2 frames to loft")
            return

        smooth_w   = dpg.get_value(self.smooth_id)
        max_gap    = dpg.get_value(self.gap_id)
        do_align   = dpg.get_value(self.align_id)
        n_frames   = len(self._frame_data)

        # ------------------------------------------------------------------
        # STEP 1 — Build per-contour tracks across all frames.
        # Each track = list of (frame_idx, pts_array, centroid) entries.
        # Matching is done by nearest centroid to the previous frame's entry.
        # ------------------------------------------------------------------
        tracks = []

        # Seed tracks from the first frame
        z0, conts0, cents0 = self._frame_data[0]
        for pts, cent in zip(conts0, cents0):
            tracks.append([(0, pts, cent)])

        for fi in range(1, n_frames):
            zi, conts_i, cents_i = self._frame_data[fi]

            # Last known centroid for every active track
            track_cents = [t[-1][2] for t in tracks]
            matched_contours = set()

            for ti, tc in enumerate(track_cents):
                best_ci, best_d = -1, float('inf')
                for ci, cc in enumerate(cents_i):
                    if ci in matched_contours:
                        continue
                    d = np.hypot(tc[0] - cc[0], tc[1] - cc[1])
                    if d < best_d:
                        best_d, best_ci = d, ci
                if best_ci >= 0:
                    tracks[ti].append((fi, conts_i[best_ci], cents_i[best_ci]))
                    matched_contours.add(best_ci)

            # Unmatched contours in this frame start new tracks
            for ci, (pts, cent) in enumerate(zip(conts_i, cents_i)):
                if ci not in matched_contours:
                    tracks.append([(fi, pts, cent)])

        # ------------------------------------------------------------------
        # STEP 2 — Gap fill: interpolate across short breaks in each track.
        # If a bubble blinked out for ≤ max_gap frames, synthesise the
        # missing rings as a linear blend so the tube stays sealed.
        # ------------------------------------------------------------------
        if max_gap > 0:
            filled_tracks = []
            for track in tracks:
                if len(track) < 2:
                    filled_tracks.append(track)
                    continue
                result = [track[0]]
                for ti in range(1, len(track)):
                    fi_prev, pts_prev, cent_prev = result[-1]
                    fi_curr, pts_curr, cent_curr = track[ti]
                    gap = fi_curr - fi_prev
                    if 1 < gap <= max_gap + 1:
                        # Linearly interpolate the missing rings
                        for g in range(1, gap):
                            t = g / gap
                            interp_pts  = pts_prev * (1.0 - t) + pts_curr * t
                            interp_cent = tuple(interp_pts.mean(axis=0))
                            result.append((fi_prev + g, interp_pts, interp_cent))
                    result.append(track[ti])
                filled_tracks.append(result)
            tracks = filled_tracks

        # ------------------------------------------------------------------
        # STEP 3 — Optional temporal smoothing along each track.
        # Rolling average of pts over a ±smooth_w window.
        # ------------------------------------------------------------------
        def smooth_track(track, half_w):
            """Return list of (frame_idx, smoothed_pts) with rolling mean."""
            result = []
            for ti, (fi, pts, _cent) in enumerate(track):
                lo = max(0, ti - half_w)
                hi = min(len(track) - 1, ti + half_w)
                avg = np.mean([track[k][1] for k in range(lo, hi + 1)], axis=0)
                result.append((fi, avg))
            return result

        # ------------------------------------------------------------------
        # STEP 4 — Loft consecutive frame pairs within each track.
        # ------------------------------------------------------------------
        all_verts   = []
        all_faces   = []
        vert_offset = 0
        face_count  = 0

        for track in tracks:
            if len(track) < 2:
                continue

            smoothed = smooth_track(track, smooth_w) if smooth_w > 0 \
                       else [(fi, pts) for fi, pts, _c in track]

            for ti in range(len(smoothed) - 1):
                fi_a, pts_a = smoothed[ti]
                fi_b, pts_b = smoothed[ti + 1]

                # Skip gaps — only loft between truly consecutive frames
                if fi_b != fi_a + 1:
                    continue

                z_a = self._frame_data[fi_a][0]
                z_b = self._frame_data[fi_b][0]
                n   = len(pts_a)
                if n < 3:
                    continue

                # Phase align: rotate ring B so vertex 0 best-matches ring A
                if do_align:
                    pts_b = self._phase_align(pts_a, pts_b)

                verts_a = np.column_stack([pts_a, np.full(n, z_a)])
                verts_b = np.column_stack([pts_b, np.full(n, z_b)])
                verts   = np.vstack([verts_a, verts_b])

                for i in range(n):
                    j  = (i + 1) % n
                    ia, ib = i + vert_offset, i + n + vert_offset
                    ja, jb = j + vert_offset, j + n + vert_offset
                    all_faces.append((ia, ja, jb))
                    all_faces.append((ia, jb, ib))
                    face_count += 2

                all_verts.append(verts)
                vert_offset += len(verts)

        if not all_verts:
            dpg.set_value(self.status_id, "No contours matched — check threshold/min area")
            return

        # --- Write OBJ ---
        name   = dpg.get_value(self.name_id)
        base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "geometry")
        os.makedirs(folder, exist_ok=True)
        path   = os.path.join(folder, f"{name}_mesh.obj")

        all_verts_np = np.vstack(all_verts)
        try:
            with open(path, "w") as f:
                f.write(f"# Digital Sculpture Studio — Contour Loft Mesh\n")
                f.write(f"# Frames: {n_frames}  "
                        f"Vertices: {len(all_verts_np)}  Faces: {face_count}\n\n")
                for v in all_verts_np:
                    f.write(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}\n")
                f.write("\n")
                for face in all_faces:
                    f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

            dpg.set_value(self.status_id,
                          f"Saved: {name}_mesh.obj  "
                          f"({len(all_verts_np):,} verts, {face_count:,} faces)")
            dpg.set_value(self.frames_id, f"Frames: {n_frames} (saved)")
        except Exception as e:
            dpg.set_value(self.status_id, f"Error: {e}")
            print(f"ContourMeshExporter error: {e}")

    # ------------------------------------------------------------------
    # Phase alignment helper
    # ------------------------------------------------------------------

    @staticmethod
    def _phase_align(pts_a, pts_b):
        """Rotate ring B (by shifting the array) to minimise total squared
        distance from ring A.  Tests ~32 evenly-spaced offsets — fast enough
        for rings up to 400 points."""
        n    = len(pts_a)
        step = max(1, n // 32)
        best_offset, best_cost = 0, float('inf')
        for offset in range(0, n, step):
            shifted = np.roll(pts_b, -offset, axis=0)
            cost    = np.sum((pts_a - shifted) ** 2)
            if cost < best_cost:
                best_cost, best_offset = cost, offset
        return np.roll(pts_b, -best_offset, axis=0)

    # ------------------------------------------------------------------
    # Arc-length resampling
    # ------------------------------------------------------------------

    @staticmethod
    def _resample_pts(pts, n_pts):
        """Resample an (N,2) float32 array to exactly n_pts evenly-spaced points."""
        if len(pts) < 2:
            return np.tile(pts[:1], (n_pts, 1)) if len(pts) else np.zeros((n_pts, 2), np.float32)
        diffs    = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cumlen   = np.r_[0.0, np.cumsum(seg_lens)]
        total    = cumlen[-1]
        if total == 0:
            return np.zeros((n_pts, 2), dtype=np.float32)
        sample = np.linspace(0, total, n_pts, endpoint=False)
        xs = np.interp(sample, cumlen, pts[:, 0])
        ys = np.interp(sample, cumlen, pts[:, 1])
        return np.column_stack([xs, ys]).astype(np.float32)

    @staticmethod
    def _resample(contour, n_pts):
        """Legacy helper — kept for compatibility."""
        pts = contour.squeeze().astype(np.float32)
        if pts.ndim == 1:
            pts = pts.reshape(1, 2)
        return ContourMeshExporterNode._resample_pts(pts, n_pts)


class RollingWindowExporterNode(BaseNode):
    """
    Rolling Window Exporter
    -----------------------
    Exports a sequence of images where each output frame is the result of
    resetting all upstream accumulators, warming them up on the N source
    frames ending at that position, and saving the final accumulated state.

    Example: Window Size = 10, output frame 20 →
      Reset accumulators, run source frames 11 → 20 through the pipeline,
      save the result as frame_0020.png.

    This produces a video where every output frame carries the temporal
    history of exactly the N source frames before it — the sliding-window
    composite technique.

    PARAMETERS:
      Result Name  — base name for the output image sequence.
      Window Size  — source frames to warm up before saving each output.
      Start Frame  — first output frame index to generate.
      End Frame    — last output frame index to generate.
      Format       — PNG (lossless) or JPG.
      JPG Quality  — JPEG compression quality (1-100).

    OUTPUT:  output_data/images/<name>_<timestamp>_rolling/
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.name_id    = dpg.generate_uuid()
        self.window_id  = dpg.generate_uuid()
        self.start_id   = dpg.generate_uuid()
        self.end_id     = dpg.generate_uuid()
        self.format_id  = dpg.generate_uuid()
        self.quality_id = dpg.generate_uuid()
        self.run_id     = dpg.generate_uuid()
        self.status_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Rolling Window Exporter")
            dpg.add_separator()
            dpg.add_input_text(
                label="Result Name", default_value="rolling_01",
                width=130, tag=self.name_id
            )
            dpg.add_slider_int(
                label="Window Size", default_value=10,
                min_value=1, max_value=300,
                width=130, tag=self.window_id
            )
            dpg.add_text("  ^ frames to warm up per output frame",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_input_int(
                label="Start Frame", default_value=0, min_value=0,
                width=100, tag=self.start_id
            )
            dpg.add_input_int(
                label="End Frame", default_value=100, min_value=0,
                width=100, tag=self.end_id
            )
            dpg.add_separator()
            dpg.add_combo(
                ["PNG", "JPG"], default_value="PNG",
                width=80, tag=self.format_id,
                callback=self._toggle_quality
            )
            dpg.add_slider_int(
                label="JPG Quality", default_value=95,
                min_value=1, max_value=100,
                width=130, tag=self.quality_id,
                show=False
            )
            dpg.add_separator()
            dpg.add_button(
                label="RUN ROLLING EXPORT >",
                tag=self.run_id,
                callback=self._run_export
            )
            dpg.add_text("Waiting...", tag=self.status_id)

        self._current_image = None
        self._out_folder    = None

    # ------------------------------------------------------------------
    # Pipeline interface — just capture incoming image each tick
    # ------------------------------------------------------------------

    def process(self, image_data, frame_index=None):
        self._current_image = image_data

    # ------------------------------------------------------------------
    # UI callbacks
    # ------------------------------------------------------------------

    def _toggle_quality(self, sender, value):
        dpg.configure_item(self.quality_id, show=(value == "JPG"))

    def _run_export(self, sender=None, data=None):
        try:
            import __main__
            run_pipeline = getattr(__main__, 'run_pipeline', None)
            all_nodes    = getattr(__main__, 'nodes', [])
            if run_pipeline is None:
                dpg.set_value(self.status_id, "Error: pipeline not ready")
                return
            self._do_rolling_export(run_pipeline, all_nodes)
        except Exception:
            import traceback
            traceback.print_exc()
            dpg.set_value(self.status_id, "Error — see terminal")

    # ------------------------------------------------------------------
    # Core rolling export loop
    # ------------------------------------------------------------------

    def _do_rolling_export(self, run_pipeline, all_nodes):
        import __main__
        from ..base import BaseNode

        window = dpg.get_value(self.window_id)
        start  = dpg.get_value(self.start_id)
        end    = dpg.get_value(self.end_id)
        name   = dpg.get_value(self.name_id)

        if end < start:
            dpg.set_value(self.status_id, "End must be >= Start")
            return

        stamp  = int(time.time())
        base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "images", f"{name}_{stamp}_rolling")
        os.makedirs(folder, exist_ok=True)
        self._out_folder = folder

        total = end - start + 1

        def _reset_node(n):
            for method_name in ('reset', '_reset', 'reset_memory'):
                method = getattr(n, method_name, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass
                    return

        dpg.set_value(self.status_id, f"Starting {total} frames (window={window})...")
        print(f"--- ROLLING EXPORT: {start} → {end}, window={window}, "
              f"output → {folder} ---")

        # Suppress other exporters during warm-up so they don't write their own
        # sequence alongside ours.  We save (batch_id_tag, old_value) and restore after.
        _suppressed = []
        for n in all_nodes:
            bid = getattr(n, 'batch_id', None)
            if bid is not None and n is not self:
                try:
                    old_val = dpg.get_value(bid)
                    if old_val:
                        dpg.set_value(bid, False)
                        _suppressed.append((bid, old_val))
                except Exception:
                    pass

        was_enabled = getattr(__main__, 'global_processing_enabled', True)
        __main__.global_processing_enabled = True
        BaseNode._advancing = True

        try:
            for out_i, out_frame in enumerate(range(start, end + 1)):
                # Fresh slate for this window — try reset/_reset/reset_memory on all nodes
                for n in all_nodes:
                    _reset_node(n)
                    n._last_output = None

                # Warm up: run the N source frames ending at out_frame
                warm_start = max(0, out_frame - window + 1)
                for warm_frame in range(warm_start, out_frame + 1):
                    run_pipeline(force_frame_index=warm_frame)

                # self._current_image now holds the pipeline output for this window
                self._save_output_frame(out_frame, folder)

                if (out_i + 1) % 5 == 0 or out_i == total - 1:
                    dpg.set_value(self.status_id,
                                  f"{out_i + 1}/{total} saved")
        finally:
            BaseNode._advancing = False
            __main__.global_processing_enabled = was_enabled
            # Restore other exporters' batch state
            for bid, old_val in _suppressed:
                try:
                    dpg.set_value(bid, old_val)
                except Exception:
                    pass

        dpg.set_value(self.status_id, f"Done — {total} frames")
        print(f"--- ROLLING EXPORT COMPLETE: {folder} ---")

    # ------------------------------------------------------------------
    # Frame save
    # ------------------------------------------------------------------

    def _save_output_frame(self, frame_num, folder):
        if self._current_image is None:
            print(f"RollingExporter: no image at frame {frame_num} — is node connected?")
            return
        try:
            name = dpg.get_value(self.name_id)
            fmt  = dpg.get_value(self.format_id)
            ext  = ".png" if fmt == "PNG" else ".jpg"
            path = os.path.join(folder, f"{name}_{frame_num:04d}{ext}")

            uint8 = (np.clip(self._current_image, 0.0, 1.0) * 255).astype(np.uint8)
            bgr   = uint8[:, :, ::-1] if uint8.ndim == 3 else uint8

            if fmt == "JPG":
                quality = dpg.get_value(self.quality_id)
                cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
            else:
                cv2.imwrite(path, bgr)
        except Exception as e:
            print(f"RollingExporter: failed to save frame {frame_num}: {e}")