import dearpygui.dearpygui as dpg
import numpy as np
import cv2 # Needed for resizing
from ..base import BaseNode

class ImageMathNode(BaseNode):
    def build_ui(self):
        self.input_a_id = dpg.generate_uuid()
        self.input_b_id = dpg.generate_uuid()
        self.input_c_id = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.op_id      = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_a_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image A (Master)")
        with dpg.node_attribute(tag=self.input_b_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image B (Slave)")
        with dpg.node_attribute(tag=self.input_c_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image C (3-way avg)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            modes = [
                "Add (A + B)",
                "Subtract (A - B)",
                "Multiply (A * B)",
                "Divide (A / B)",
                "Average ((A+B)/2)",
                "Average 3 ((A+B+C)/3)",
                "Difference (|A-B|)",
                "Screen (Lighten)",
                "Max (Lighten)",
                "Min (Darken)"
            ]
            dpg.add_combo(modes, default_value="Average ((A+B)/2)", width=160, tag=self.op_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Combined Out")

    def match_dimensions(self, master, slave):
        # Force 'slave' image to match 'master' dimensions and channels
        if slave is None: return master
        
        h, w = master.shape[:2]
        h2, w2 = slave.shape[:2]
        
        # 1. Resize if dimensions differ
        if (h, w) != (h2, w2):
            slave = cv2.resize(slave, (w, h), interpolation=cv2.INTER_LINEAR)
            
        # 2. Match Channels (Gray vs RGB)
        # Master is RGB (3), Slave is Gray (2) -> Stack Slave
        if len(master.shape) == 3 and len(slave.shape) == 2:
            slave = np.dstack((slave, slave, slave))
            
        # Master is Gray (2), Slave is RGB (3) -> Grayscale Slave
        elif len(master.shape) == 2 and len(slave.shape) == 3:
            slave = np.mean(slave, axis=2)
            
        return slave

    def process(self, img_a, img_b, img_c=None):
        if img_a is None: return img_b
        if img_b is None: return img_a

        # CRASH PROOFING: Force B (and C) to match A
        try:
            img_b = self.match_dimensions(img_a, img_b)
        except Exception:
            return img_a

        mode = dpg.get_value(self.op_id)

        # 3-way average: needs all three inputs
        if mode == "Average 3 ((A+B+C)/3)":
            if img_c is not None:
                try:
                    img_c = self.match_dimensions(img_a, img_c)
                except Exception:
                    img_c = None
            if img_c is not None:
                return np.clip((img_a + img_b + img_c) / 3.0, 0, 1)
            else:
                # Fall back to A+B average if C isn't connected
                return (img_a + img_b) / 2.0

        # --- Standard 2-input MATH OPERATIONS ---
        if mode == "Add (A + B)":
            return np.clip(img_a + img_b, 0, 1)
        elif mode == "Subtract (A - B)":
            return np.clip(img_a - img_b, 0, 1)
        elif mode == "Multiply (A * B)":
            return img_a * img_b
        elif mode == "Divide (A / B)":
            epsilon = 0.001
            return np.clip(img_a / (img_b + epsilon), 0, 1)
        elif mode == "Average ((A+B)/2)":
            return (img_a + img_b) / 2.0
        elif mode == "Difference (|A-B|)":
            return np.abs(img_a - img_b)
        elif mode == "Screen (Lighten)":
            return 1.0 - (1.0 - img_a) * (1.0 - img_b)
        elif mode == "Max (Lighten)":
            return np.maximum(img_a, img_b)
        elif mode == "Min (Darken)":
            return np.minimum(img_a, img_b)

        return img_a
    # --- TOOL 2: FLOAT SCALER (Fine Tune) ---
class FloatMathNode(BaseNode):
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.val_id = dpg.generate_uuid()
        self.op_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_combo(["Multiply (*)", "Divide (/)", "Add (+)", "Power (^)", "Threshold (>)"], default_value="Multiply (*)", width=120, tag=self.op_id)
            # DRAG FLOAT allows infinite precision (unlike Slider)
            dpg.add_drag_float(label="Value", default_value=1.0, speed=0.001, width=100, tag=self.val_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Result Out")

    def process(self, img):
        if img is None: return None
        
        val = dpg.get_value(self.val_id)
        mode = dpg.get_value(self.op_id)
        
        if mode == "Multiply (*)":
            return np.clip(img * val, 0, 1)
        elif mode == "Divide (/)":
            if val == 0: val = 0.001
            return np.clip(img / val, 0, 1)
        elif mode == "Add (+)":
            return np.clip(img + val, 0, 1)
        elif mode == "Power (^)":
            # Gamma Correction logic
            return np.clip(np.power(img, val), 0, 1)
        elif mode == "Threshold (>)":
            # Hard cut
            return (img > val).astype(np.float32)
            
        return img