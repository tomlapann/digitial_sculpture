import dearpygui.dearpygui as dpg
import numpy as np
import cv2 
from ..base import BaseNode

class ImageViewerNode(BaseNode):
    def __init__(self, label, pos):
        self.texture_tag = dpg.generate_uuid()
        # We set a fixed "Max" container size. 
        # 640x480 is a good balance for a node editor.
        self.max_w = 640
        self.max_h = 480
        self.register_texture()
        super().__init__(label, pos)

    def register_texture(self):
        # Initialize a black texture
        blank_data = np.zeros(self.max_w * self.max_h * 4, dtype=np.float32)
        
        if not dpg.does_item_exist("texture_registry"):
            dpg.add_texture_registry(tag="texture_registry", show=False)
            
        # We use a static tag so we can update it later
        dpg.add_dynamic_texture(width=self.max_w, height=self.max_h, default_value=blank_data, tag=self.texture_tag, parent="texture_registry")

    def build_ui(self):
        self.input_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            # Display the texture
            dpg.add_image(self.texture_tag, width=self.max_w, height=self.max_h)

    def update_image(self, image_data):
        if image_data is None: return

        # 1. CALCULATE ASPECT RATIO (Letterboxing Logic)
        img_h, img_w = image_data.shape[:2]
        aspect = img_w / img_h
        
        # Target dimensions (Fit within 640x480)
        target_w = self.max_w
        target_h = int(target_w / aspect)
        
        if target_h > self.max_h:
            target_h = self.max_h
            target_w = int(target_h * aspect)

        # 2. RESIZE IMAGE
        resized_img = cv2.resize(image_data, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # 3. HANDLE CHANNELS (RGB -> RGBA)
        if len(resized_img.shape) == 3 and resized_img.shape[2] == 3:
            alpha = np.ones((target_h, target_w, 1), dtype=np.float32)
            resized_img = np.concatenate([resized_img, alpha], axis=2)
        elif len(resized_img.shape) == 2:
            gray = resized_img
            alpha = np.ones((target_h, target_w), dtype=np.float32)
            resized_img = np.dstack((gray, gray, gray, alpha))

        # 4. PASTE INTO BLACK CANVAS (Centering)
        # Create full black canvas
        canvas = np.zeros((self.max_h, self.max_w, 4), dtype=np.float32)
        canvas[:, :, 3] = 1.0 # Set Alpha to 1 (Visible)
        
        # Calculate center offsets
        y_off = (self.max_h - target_h) // 2
        x_off = (self.max_w - target_w) // 2
        
        # Paste resized image into the center of the canvas
        canvas[y_off:y_off+target_h, x_off:x_off+target_w] = resized_img

        # 5. PUSH TO GPU
        flat_data = canvas.ravel()
        dpg.set_value(self.texture_tag, flat_data)