import dearpygui.dearpygui as dpg
import cv2
import numpy as np
import os
import glob
from ..base import BaseNode

# --- VIDEO LOADER ---
class VideoLoaderNode(BaseNode):
    def build_ui(self):
        # 1. IDs
        self.output_id = dpg.generate_uuid()
        self.path_id = dpg.generate_uuid()
        self.scrub_id = dpg.generate_uuid()
        self.info_id = dpg.generate_uuid()
        
        # Batch IDs
        self.group_batch_id = dpg.generate_uuid()
        self.batch_start_id = dpg.generate_uuid()
        self.batch_end_id = dpg.generate_uuid()
        self.batch_step_id = dpg.generate_uuid()
        self.batch_btn_id = dpg.generate_uuid()

        # 2. OUTPUT PIN (Top)
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Stream Out")

        # 3. MAIN CONTROLS (Static Attribute)
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Video Source:")
            dpg.add_input_text(default_value="my_video.mp4", width=150, tag=self.path_id)
            dpg.add_button(label="Load Video", callback=self.load_video)
            
            dpg.add_separator()
            dpg.add_combo(["Single Frame Test", "Batch Processing"], default_value="Single Frame Test", width=150, callback=self.toggle_mode)

        # 4. SCRUBBER (Static Attribute)
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_int(label="Frame", default_value=0, max_value=100, width=120, tag=self.scrub_id)
            dpg.add_text("No Video Loaded", tag=self.info_id)

        # 5. BATCH SETTINGS (FIXED NESTING)
        # We must create an Attribute FIRST, then put the Group inside it.
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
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
        # Toggle visibility of the GROUP, not the attribute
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
                
                # Update batch end safely
                if dpg.does_item_exist(self.batch_end_id):
                    dpg.set_value(self.batch_end_id, int(self.total_frames-1))

                dpg.set_value(self.info_id, f"Loaded: {self.total_frames} Frames")
            else:
                dpg.set_value(self.info_id, "Error: 0 Frames")
        else:
            dpg.set_value(self.info_id, "Error: Check Path")
            self.cap = None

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
    def build_ui(self):
        self.output_id = dpg.generate_uuid()
        self.path_id = dpg.generate_uuid()
        self.scrub_id = dpg.generate_uuid()
        self.info_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Sequence Out")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Folder Path:")
            dpg.add_input_text(default_value="/path/to/sequence", width=150, tag=self.path_id)
            dpg.add_button(label="Load Seq", callback=self.load_sequence)
            dpg.add_separator()
            dpg.add_slider_int(label="Index", default_value=0, max_value=10, width=150, tag=self.scrub_id)
            dpg.add_text("No Folder Loaded", tag=self.info_id)

        self.image_files = []

    def load_sequence(self, sender, data):
        folder = dpg.get_value(self.path_id)
        types = ('*.jpg', '*.png', '*.jpeg')
        self.image_files = []
        for t in types:
            self.image_files.extend(glob.glob(os.path.join(folder, t)))
        
        self.image_files.sort()
        count = len(self.image_files)
        
        if count > 0:
            dpg.configure_item(self.scrub_id, max_value=count-1)
            dpg.set_value(self.info_id, f"Found {count} Images")
        else:
            dpg.set_value(self.info_id, "No images found")

    def get_frame(self, force_frame=None):
        if not self.image_files: return None
        
        if force_frame is not None:
            idx = int(force_frame)
            dpg.set_value(self.scrub_id, idx)
        else:
            idx = dpg.get_value(self.scrub_id)
            
        if idx >= len(self.image_files): return None
        
        frame = cv2.imread(self.image_files[idx])
        if frame is None: return None
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb.astype(np.float32) / 255.0