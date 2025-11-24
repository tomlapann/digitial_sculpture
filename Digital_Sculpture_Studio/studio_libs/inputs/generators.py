import dearpygui.dearpygui as dpg
import numpy as np
from ..base import BaseNode

class PatternGenNode(BaseNode):
    def build_ui(self):
        self.output_id = dpg.generate_uuid()
        
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("100x100 Array Gen")
            
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Data Out")

    def generate(self):
        # 1. Create a blank 100x100 grid
        # Format: (Height, Width, 3 Channels RGB)
        width, height = 100, 100
        image = np.zeros((height, width, 3), dtype=np.float32)

        # 2. CREATE THE PATTERN (The "Logic")
        # Create a grid of coordinate numbers (0..99)
        y, x = np.indices((height, width))

        # LOGIC A: Diagonal Gradient (Red)
        # We normalize x+y to be between 0 and 1
        diagonal = (x + y) / (width + height)
        image[:, :, 0] = diagonal # Red Channel

        # LOGIC B: The "Sawtooth" Banding (Green)
        # Using Modulo (%) to create stripes every 20 pixels
        stripes = (x % 20) / 20.0
        image[:, :, 1] = stripes # Green Channel

        # LOGIC C: Blue Noise (Randomness)
        image[:, :, 2] = np.random.rand(height, width) * 0.5

        return image