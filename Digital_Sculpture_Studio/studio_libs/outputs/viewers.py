import dearpygui.dearpygui as dpg
import numpy as np
import cv2
import os
import time
from ..base import BaseNode

class ImageViewerNode(BaseNode):
    """
    Viewer
    ------
    Displays the current pipeline output as a live image inside the node graph.
    Connect the output of any processing node to see the result update in real time.

    ZOOM — scale the preview up or down (0.1 = tiny thumbnail, 2.0 = large).
           The image always fits the aspect ratio of the source — no stretching.

    TIP: You can have multiple Viewers at different zoom levels in the same
    graph to monitor several stages of the pipeline simultaneously.
    """
    def __init__(self, label, pos):
        self.texture_tag = dpg.generate_uuid()
        self.image_widget_id = dpg.generate_uuid() # ID for the displayed image
        
        # Internal sizing
        self.max_w = 1280 # Support HD
        self.max_h = 720
        self.register_texture()
        super().__init__(label, pos)

    def register_texture(self):
        # Create a large blank texture container
        blank_data = np.zeros(self.max_w * self.max_h * 4, dtype=np.float32)
        
        if not dpg.does_item_exist("texture_registry"):
            dpg.add_texture_registry(tag="texture_registry", show=False)
            
        dpg.add_dynamic_texture(width=self.max_w, height=self.max_h, default_value=blank_data, tag=self.texture_tag, parent="texture_registry")

    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.scale_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream")

        # CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            # Scale Slider (0.1 = Tiny Thumbnail, 1.0 = Full Size)
            dpg.add_slider_float(label="Zoom", default_value=0.5, min_value=0.1, max_value=2.0, width=100, tag=self.scale_id, callback=self.resize_view)

            # The Image Widget
            dpg.add_image(self.texture_tag, width=320, height=180, tag=self.image_widget_id)

    def resize_view(self, sender, val):
        # Dynamically change the size of the image widget on screen
        new_w = int(640 * val)
        new_h = int(360 * val)
        dpg.configure_item(self.image_widget_id, width=new_w, height=new_h)

    def update_image(self, image_data):
        if image_data is None: return

        # 1. Aspect Ratio Fit
        img_h, img_w = image_data.shape[:2]
        aspect = img_w / img_h
        
        target_w = self.max_w
        target_h = int(target_w / aspect)
        
        if target_h > self.max_h:
            target_h = self.max_h
            target_w = int(target_h * aspect)

        # 2. Resize
        resized_img = cv2.resize(image_data, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # 3. Channels
        if len(resized_img.shape) == 3 and resized_img.shape[2] == 3:
            alpha = np.ones((target_h, target_w, 1), dtype=np.float32)
            resized_img = np.concatenate([resized_img, alpha], axis=2)
        elif len(resized_img.shape) == 2:
            gray = resized_img
            alpha = np.ones((target_h, target_w), dtype=np.float32)
            resized_img = np.dstack((gray, gray, gray, alpha))

        # 4. Center on Canvas
        canvas = np.zeros((self.max_h, self.max_w, 4), dtype=np.float32)
        canvas[:, :, 3] = 1.0 
        
        y_off = (self.max_h - target_h) // 2
        x_off = (self.max_w - target_w) // 2
        
        canvas[y_off:y_off+target_h, x_off:x_off+target_w] = resized_img

        dpg.set_value(self.texture_tag, canvas.ravel())


class StudioHubNode(BaseNode):
    """
    Studio Hub
    ----------
    The central node for your workspace.  Connect the last node in your
    processing chain to the "Image In" pin and use the hub for everything
    else: previewing, saving, and batch exporting.

    LIVE PREVIEW
      The built-in viewer shows whatever arrives at the input.
      Use the Zoom slider to scale the preview up or down.

    SAVE FRAME
      Saves the current frame to output_data/images/<name>_single.png/jpg.

    SAVE CHECKPOINT
      Saves the frame AND your workspace JSON together into a timestamped
      folder in output_data/checkpoints/.  Lets you recreate any result later.

    SAVE WORKSPACE
      Writes workspace.json to the project root.  Use System > Load Workspace
      to reload your node layout and settings.

    BATCH EXPORT
      Set Start / End / Step, then click "RUN BATCH >" to step through every
      frame in that range, process it through the full pipeline, and save
      each result automatically to output_data/images/<name>_seq/.
      Requires a Video Loader or Image Sequence node upstream.
    """

    def __init__(self, label, pos):
        self.texture_tag = dpg.generate_uuid()
        self.image_widget_id = dpg.generate_uuid()
        self.max_w = 1280
        self.max_h = 720
        self._register_texture()
        self._current_image = None
        self._seq_folder = None
        self._session_getter = None   # wired by app.py after spawn
        super().__init__(label, pos)

    # ------------------------------------------------------------------
    # Texture setup
    # ------------------------------------------------------------------

    def _register_texture(self):
        blank = np.zeros(self.max_w * self.max_h * 4, dtype=np.float32)
        if not dpg.does_item_exist("texture_registry"):
            dpg.add_texture_registry(tag="texture_registry", show=False)
        dpg.add_dynamic_texture(
            width=self.max_w, height=self.max_h,
            default_value=blank,
            tag=self.texture_tag,
            parent="texture_registry"
        )

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def build_ui(self):
        self.input_id        = dpg.generate_uuid()
        self.scale_id        = dpg.generate_uuid()
        self.name_id         = dpg.generate_uuid()
        self.format_id       = dpg.generate_uuid()
        self.quality_id      = dpg.generate_uuid()
        self.save_btn_id     = dpg.generate_uuid()
        self.chk_btn_id      = dpg.generate_uuid()
        self.ws_btn_id       = dpg.generate_uuid()
        self.status_id       = dpg.generate_uuid()
        self.batch_start_id  = dpg.generate_uuid()
        self.batch_end_id    = dpg.generate_uuid()
        self.batch_step_id   = dpg.generate_uuid()
        self.batch_btn_id    = dpg.generate_uuid()
        self.batch_status_id = dpg.generate_uuid()

        # INPUT PIN
        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        # PREVIEW
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_float(
                label="Zoom", default_value=0.75,
                min_value=0.1, max_value=2.0,
                width=140, tag=self.scale_id,
                callback=self._resize_view
            )
            dpg.add_image(self.texture_tag, width=480, height=270, tag=self.image_widget_id)

        # SAVE CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("--- SAVE ---")
            dpg.add_input_text(label="Name", default_value="result_01", width=140, tag=self.name_id)
            dpg.add_combo(["PNG", "JPG"], default_value="PNG", width=80, tag=self.format_id, callback=self._toggle_quality)
            dpg.add_slider_int(
                label="JPG Quality", default_value=95,
                min_value=1, max_value=100,
                width=140, tag=self.quality_id, show=False
            )
            dpg.add_button(label="Save Frame",      tag=self.save_btn_id, callback=self._save_frame)
            dpg.add_button(label="Save Checkpoint", tag=self.chk_btn_id,  callback=self._save_checkpoint)
            dpg.add_button(label="Save Workspace",  tag=self.ws_btn_id,   callback=self._save_workspace)
            dpg.add_text("Waiting...", tag=self.status_id)

        # BATCH EXPORT
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("--- BATCH EXPORT ---")
            dpg.add_input_int(label="Start", default_value=0,   width=100, tag=self.batch_start_id)
            dpg.add_input_int(label="End",   default_value=100, width=100, tag=self.batch_end_id)
            dpg.add_input_int(label="Step",  default_value=1, min_value=1, width=100, tag=self.batch_step_id)
            dpg.add_button(label="RUN BATCH >", tag=self.batch_btn_id)
            dpg.add_text("Idle", tag=self.batch_status_id)

    # ------------------------------------------------------------------
    # UI callbacks
    # ------------------------------------------------------------------

    def _resize_view(self, sender, val):
        new_w = int(640 * val)
        new_h = int(360 * val)
        dpg.configure_item(self.image_widget_id, width=new_w, height=new_h)

    def _toggle_quality(self, sender, value):
        dpg.configure_item(self.quality_id, show=(value == "JPG"))

    # ------------------------------------------------------------------
    # Pipeline interface — called every tick by run_pipeline()
    # ------------------------------------------------------------------

    def update_image(self, image_data, frame_index=None):
        """Display the incoming image.  During a batch run (frame_index is
        not None) also auto-save the frame to the sequence folder."""
        if image_data is not None:
            self._current_image = image_data
            self._draw(image_data)

        if frame_index is not None and image_data is not None:
            self._write_to_disk(frame_index)

    def _draw(self, image_data):
        """Resize the image to fit the texture canvas and push it to DPG."""
        img_h, img_w = image_data.shape[:2]
        aspect = img_w / img_h
        target_w = self.max_w
        target_h = int(target_w / aspect)
        if target_h > self.max_h:
            target_h = self.max_h
            target_w = int(target_h * aspect)

        resized = cv2.resize(image_data, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        if len(resized.shape) == 3 and resized.shape[2] == 3:
            alpha = np.ones((target_h, target_w, 1), dtype=np.float32)
            resized = np.concatenate([resized, alpha], axis=2)
        elif len(resized.shape) == 2:
            alpha = np.ones((target_h, target_w), dtype=np.float32)
            resized = np.dstack((resized, resized, resized, alpha))

        canvas = np.zeros((self.max_h, self.max_w, 4), dtype=np.float32)
        canvas[:, :, 3] = 1.0
        y_off = (self.max_h - target_h) // 2
        x_off = (self.max_w - target_w) // 2
        canvas[y_off:y_off + target_h, x_off:x_off + target_w] = resized
        dpg.set_value(self.texture_tag, canvas.ravel())

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------

    def _save_frame(self, sender=None, data=None):
        """Save the current frame as a single file."""
        self._seq_folder = None   # force single-file naming
        self._write_to_disk(None)

    def _save_checkpoint(self, sender=None, data=None):
        """Save the current frame AND workspace JSON into a timestamped folder."""
        if self._current_image is None:
            dpg.set_value(self.status_id, "No image — connect a node first")
            return
        try:
            name   = dpg.get_value(self.name_id)
            fmt    = dpg.get_value(self.format_id)
            stamp  = int(time.time())
            base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            folder = os.path.join(base, "output_data", "checkpoints", f"{name}_{stamp}")
            os.makedirs(folder, exist_ok=True)

            ext      = ".png" if fmt == "PNG" else ".jpg"
            img_path = os.path.join(folder, f"{name}{ext}")
            self._write_image(self._current_image, img_path, fmt)

            if self._session_getter is not None:
                from ..session import SessionManager
                nodes, active_links = self._session_getter()
                SessionManager().save_session(
                    os.path.join(folder, "workspace.json"), nodes, active_links)
                dpg.set_value(self.status_id, "Checkpoint saved")
            else:
                dpg.set_value(self.status_id, "Image saved (no session)")

            print(f"Checkpoint → {folder}")
        except Exception as e:
            print(f"Checkpoint error: {e}")
            dpg.set_value(self.status_id, "Error — see terminal")

    def _save_workspace(self, sender=None, data=None):
        """Save just the workspace JSON to the project root."""
        if self._session_getter is None:
            dpg.set_value(self.status_id, "Not connected — re-spawn hub")
            return
        try:
            from ..session import SessionManager
            nodes, active_links = self._session_getter()
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            path = os.path.join(base, "workspace.json")
            SessionManager().save_session(path, nodes, active_links)
            dpg.set_value(self.status_id, "Workspace saved")
            print(f"Workspace → {path}")
        except Exception as e:
            print(f"Save workspace error: {e}")
            dpg.set_value(self.status_id, "Error — see terminal")

    # ------------------------------------------------------------------
    # Core image writing
    # ------------------------------------------------------------------

    def _write_to_disk(self, frame_num):
        if self._current_image is None:
            return
        try:
            name = dpg.get_value(self.name_id)
            fmt  = dpg.get_value(self.format_id)
            ext  = ".png" if fmt == "PNG" else ".jpg"
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

            if frame_num is not None:
                if self._seq_folder is None:
                    self._seq_folder = os.path.join(
                        base, "output_data", "images", f"{name}_seq")
                    os.makedirs(self._seq_folder, exist_ok=True)
                filename = f"{name}_{frame_num:04d}{ext}"
                path = os.path.join(self._seq_folder, filename)
            else:
                folder = os.path.join(base, "output_data", "images")
                os.makedirs(folder, exist_ok=True)
                filename = f"{name}_single{ext}"
                path = os.path.join(folder, filename)
                self._seq_folder = None

            self._write_image(self._current_image, path, fmt)
            dpg.set_value(self.status_id, f"Saved: {filename}")

        except Exception as e:
            print(f"StudioHub save error: {e}")
            dpg.set_value(self.status_id, "Error — see terminal")

    def _write_image(self, img_array, path, fmt):
        """Convert float32 RGB (0-1) to uint8 BGR and write to disk."""
        uint8 = (np.clip(img_array, 0.0, 1.0) * 255).astype(np.uint8)
        bgr = uint8 if uint8.ndim == 2 else uint8[:, :, ::-1]
        if fmt == "JPG":
            quality = dpg.get_value(self.quality_id)
            cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        else:
            cv2.imwrite(path, bgr)