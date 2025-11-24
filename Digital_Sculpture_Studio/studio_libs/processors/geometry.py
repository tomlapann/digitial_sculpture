import dearpygui.dearpygui as dpg
import numpy as np
from ..base import BaseNode

class ImageToPointCloudNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.height_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask Input (B&W)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Z-Height Scale")
            dpg.add_slider_float(default_value=1.0, max_value=10.0, width=100, tag=self.height_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("3D Geometry Out")

    def process(self, input_image):
        if input_image is None: return None

        # 1. Get Settings
        z_scale = dpg.get_value(self.height_id)

        # 2. FLATTEN LOGIC
        # We only need one channel (Brightness) to determine if a point exists
        # If input is RGB, take average. If grayscale, take as is.
        if len(input_image.shape) == 3:
            grid = np.mean(input_image, axis=2)
        else:
            grid = input_image

        # 3. FIND PIXELS (The Magic NumPy Command)
        # np.argwhere returns a list of coordinates [y, x] for every pixel > 0
        # We check for pixels brighter than 0.1 (to ignore pure black background)
        pixel_coords = np.argwhere(grid > 0.1)

        # 4. CONSTRUCT 3D POINTS
        # pixel_coords is currently [[y, x], [y, x]...]
        # We need [[x, y, z], [x, y, z]...]
        
        # Extract Y and X lists
        ys = pixel_coords[:, 0]
        xs = pixel_coords[:, 1]
        
        # Get Brightness values for Z height
        # This is cool: Brighter pixels = Taller mountains
        zs = grid[ys, xs] * z_scale

        # Stack them into a clean 3D list: (X, Y, Z)
        # We perform a column stack
        point_cloud = np.column_stack((xs, ys, zs))

        return point_cloud
