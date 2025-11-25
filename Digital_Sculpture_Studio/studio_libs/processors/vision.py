import dearpygui.dearpygui as dpg
import cv2
import numpy as np
from ..base import BaseNode

# --- TOOL 1: MORPHOLOGY (Erode/Dilate) ---
class MorphNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mode_id = dpg.generate_uuid()
        self.iter_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_combo(["Dilate (Expand)", "Erode (Shrink)", "Blur"], default_value="Dilate (Expand)", width=120, tag=self.mode_id)
            dpg.add_slider_int(label="Strength", default_value=1, max_value=10, width=100, tag=self.iter_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Modified Out")

    def process(self, input_image):
        if input_image is None: return None
        
        mode = dpg.get_value(self.mode_id)
        strength = dpg.get_value(self.iter_id)
        
        kernel = np.ones((3,3), np.uint8)
        # Convert float (0.0-1.0) to int (0-255) for OpenCV
        img_uint8 = (input_image * 255).astype(np.uint8)

        if mode == "Dilate (Expand)":
            result = cv2.dilate(img_uint8, kernel, iterations=strength)
        elif mode == "Erode (Shrink)":
            result = cv2.erode(img_uint8, kernel, iterations=strength)
        elif mode == "Blur":
            k_size = (strength * 2) + 1 
            result = cv2.GaussianBlur(img_uint8, (k_size, k_size), 0)
            
        return result.astype(np.float32) / 255.0

# --- TOOL 2: AUTO-THRESHOLD (The Smart Node) ---
class AutoThresholdNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.bias_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Raw Image")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_float(label="Bias Offset", default_value=0.0, min_value=-0.5, max_value=0.5, width=120, tag=self.bias_id)
            dpg.add_text("Auto-Calculated Limit: 0.0", tag=self.node_id + "_info") 

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Corrected Mask")

    def process(self, input_image):
        if input_image is None: return None
        
        avg_brightness = np.mean(input_image)
        bias = dpg.get_value(self.bias_id)
        limit = avg_brightness + bias
        
        try:
            dpg.set_value(self.node_id + "_info", f"Auto-Limit: {limit:.2f}")
        except: pass

        if len(input_image.shape) == 3:
            grayscale = np.mean(input_image, axis=2)
        else:
            grayscale = input_image
        
        mask = (grayscale > limit).astype(np.float32)
        return np.dstack((mask, mask, mask))

# --- TOOL 3: TIME FEEDBACK (The Ghost Node) ---
class TimeFeedbackNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.factor_id = dpg.generate_uuid()
        self.reset_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Stream")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Ghosting Amount")
            dpg.add_slider_float(default_value=0.5, max_value=0.99, width=120, tag=self.factor_id)
            dpg.add_button(label="Reset Memory", callback=self.reset_memory, tag=self.reset_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Smoothed Out")

        self.last_frame = None

    def reset_memory(self):
        self.last_frame = None

    def process(self, input_image):
        if input_image is None: return None
        
        ghost_factor = dpg.get_value(self.factor_id)
        
        # Initialize if empty or size changed
        if self.last_frame is None or self.last_frame.shape != input_image.shape:
            self.last_frame = input_image
            return input_image
        
        # Blend: New = (Input * (1-F)) + (Old * F)
        blended = (input_image * (1.0 - ghost_factor)) + (self.last_frame * ghost_factor)
        
        self.last_frame = blended
        return blended