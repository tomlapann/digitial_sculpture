import dearpygui.dearpygui as dpg
import numpy as np
import os
from ..base import BaseNode

class PlyWriterNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.status_id = dpg.generate_uuid()
        self.name_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("3D Geometry In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_input_text(label="Filename", default_value="cloud", width=100, tag=self.name_id)
            dpg.add_button(label="EXPORT .PLY", callback=self.save_ply)
            dpg.add_text("Waiting...", tag=self.status_id)

        self.current_geometry = None

    def save_ply(self, sender, data):
        if self.current_geometry is None:
            dpg.set_value(self.status_id, "No Geometry Data!")
            return

        try:
            filename = dpg.get_value(self.name_id) + ".ply"
            base_folder = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            output_folder = os.path.join(base_folder, 'output_data', 'geometry')
            
            if not os.path.exists(output_folder): os.makedirs(output_folder)
            full_path = os.path.join(output_folder, filename)

            # HEADER FOR PLY FILE (Standard 3D Format)
            point_count = len(self.current_geometry)
            header = f"""ply
format ascii 1.0
element vertex {point_count}
property float x
property float y
property float z
end_header
"""
            # WRITE DATA
            with open(full_path, "w") as f:
                f.write(header)
                # Fast numpy save to text
                np.savetxt(f, self.current_geometry, fmt="%.3f %.3f %.3f")

            dpg.set_value(self.status_id, f"Saved: {filename}")
            print(f"DEBUG: Wrote {point_count} points to {full_path}")

        except Exception as e:
            dpg.set_value(self.status_id, "Error! See Terminal")
            print(e)