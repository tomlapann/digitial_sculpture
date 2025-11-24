import dearpygui.dearpygui as dpg
import numpy as np
from ..base import BaseNode

class ImageViewerNode(BaseNode):
    def __init__(self, label, pos):
        # We need to initialize the texture container BEFORE building UI
        self.texture_tag = dpg.generate_uuid()
        self.register_texture()
        super().__init__(label, pos)

    def register_texture(self):
        # Create a blank black 100x100 texture placeholder
        # DPG needs 4 channels (RGBA), flattened list
        blank_data = np.zeros(100*100*4, dtype=np.float32)
        
        # Ensure registry exists
        if not dpg.does_item_exist("texture_registry"):
            dpg.add_texture_registry(tag="texture_registry", show=False)
            
        dpg.add_dynamic_texture(width=100, height=100, default_value=blank_data, tag=self.texture_tag, parent="texture_registry")

    def build_ui(self):
        self.input_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            # Display the texture on the node
            dpg.add_image(self.texture_tag, width=100, height=100)

    def update_image(self, image_data):
        if image_data is None: return

        # 1. Ensure dimensions match (Resize if needed)
        # For this prototype, we assume 100x100.
        
        # 2. Add Alpha Channel if missing (RGB -> RGBA)
        if image_data.shape[2] == 3:
            # Add a solid alpha channel (1.0)
            alpha = np.ones((100, 100, 1), dtype=np.float32)
            image_data = np.concatenate([image_data, alpha], axis=2)

        # 3. Flatten to 1D array for DPG
        flat_data = image_data.ravel()
        
        # 4. Push to GPU
        dpg.set_value(self.texture_tag, flat_data)