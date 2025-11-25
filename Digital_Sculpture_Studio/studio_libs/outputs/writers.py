import dearpygui.dearpygui as dpg
import numpy as np
import os
import time
from ..base import BaseNode

class PlyWriterNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.status_id = dpg.generate_uuid()
        self.name_id = dpg.generate_uuid()
        self.auto_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Geometry In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_input_text(label="Result Name", default_value="scan_01", width=120, tag=self.name_id)
            dpg.add_checkbox(label="Batch Enabled", default_value=True, tag=self.auto_id)
            dpg.add_button(label="Save Single", callback=self.save_manual)
            dpg.add_text("Waiting...", tag=self.status_id)

        self.current_geometry = None
        # This keeps track of where to save the current batch
        self.batch_folder = None 

    def process(self, geometry_data, frame_index=None):
        self.current_geometry = geometry_data
        
        # If we receive a frame index, it means a Batch Loop is running
        if frame_index is not None and dpg.get_value(self.auto_id):
            self.save_to_disk(frame_index)

    def save_manual(self, s, d):
        self.save_to_disk(None)

    def save_to_disk(self, frame_num):
        if self.current_geometry is None: return

        try:
            name = dpg.get_value(self.name_id)
            
            # 1. DETERMINE FOLDER
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            
            if frame_num is not None:
                # BATCH MODE: Create a dedicated folder for this run
                # e.g. output_data/geometry/scan_01_batch/
                if self.batch_folder is None:
                    self.batch_folder = os.path.join(base, 'output_data', 'geometry', f"{name}_batch")
                    if not os.path.exists(self.batch_folder): os.makedirs(self.batch_folder)
                
                folder = self.batch_folder
                filename = f"{name}_{frame_num:04d}.ply"
            else:
                # SINGLE MODE: Save directly to geometry folder
                folder = os.path.join(base, 'output_data', 'geometry')
                if not os.path.exists(folder): os.makedirs(folder)
                filename = f"{name}_single.ply"
                self.batch_folder = None # Reset batch memory

            full_path = os.path.join(folder, filename)

            # 2. WRITE FILE
            header = f"ply\nformat ascii 1.0\nelement vertex {len(self.current_geometry)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
            
            with open(full_path, "w") as f:
                f.write(header)
                np.savetxt(f, self.current_geometry, fmt="%.3f %.3f %.3f")

            dpg.set_value(self.status_id, f"Saved: {filename}")

        except Exception as e:
            print(f"Error: {e}")