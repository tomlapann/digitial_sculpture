import dearpygui.dearpygui as dpg
import numpy as np
import cv2 # Needed for resizing
from ..base import BaseNode

class ImageMathNode(BaseNode):
    """
    Blend two (or three) images together using Photoshop-style blend modes.

    Inputs:
        A  — base / bottom layer
        B  — blend / top layer
        C  — tertiary (only used by Average 3)

    Opacity slider lerps the result back toward A (0 = all A, 1 = full blend).

    Blend mode reference
    --------------------
    Basic
      Add            clip(A + B)
      Subtract       clip(A - B)
      Multiply       A * B          (darkens; neutral = white)
      Divide         clip(A / B)    (lightens)
      Average        (A + B) / 2
      Average 3      (A + B + C) / 3
      Difference     |A - B|        (0 when identical)

    Light & Contrast
      Screen         1 - (1-A)(1-B) (brightens; neutral = black)
      Overlay        Multiply in darks, Screen in lights (A is base)
      Soft Light     Gentle Overlay — Pegtop formula
      Hard Light     Overlay with A/B roles swapped (B drives contrast)
      Vivid Light    Color Dodge in lights, Color Burn in darks

    Dodge & Burn
      Color Dodge    clip(A / (1 - B))  — extreme brightening
      Color Burn     1 - clip((1-A) / B) — extreme darkening
      Linear Burn    clip(A + B - 1)     — darkens

    Logic
      Max            brightest pixel wins
      Min            darkest pixel wins
      Exclusion      A + B - 2AB         (low-contrast difference)

    Colour Modes  (converts to LAB; keeps one layer's channel)
      Luminosity     Lightness from B,  Colour (AB) from A
      Color          Colour (AB) from B, Lightness from A
    """

    def build_ui(self):
        self.input_a_id  = dpg.generate_uuid()
        self.input_b_id  = dpg.generate_uuid()
        self.input_c_id  = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.op_id       = dpg.generate_uuid()
        self.opacity_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_a_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image A (Primary)")
        with dpg.node_attribute(tag=self.input_b_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image B (Secondary)")
        with dpg.node_attribute(tag=self.input_c_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image C (Tertiary)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            modes = [
                # Basic
                "Add (A + B)",
                "Subtract (A - B)",
                "Multiply (A * B)",
                "Divide (A / B)",
                "Average ((A+B)/2)",
                "Average 3 ((A+B+C)/3)",
                "Difference (|A-B|)",
                # Light & Contrast
                "Screen",
                "Overlay",
                "Soft Light",
                "Hard Light",
                "Vivid Light",
                # Dodge & Burn
                "Color Dodge",
                "Color Burn",
                "Linear Burn",
                # Logic
                "Max (Lighten)",
                "Min (Darken)",
                "Exclusion",
                # Colour Modes
                "Luminosity",
                "Color",
            ]
            dpg.add_combo(modes, default_value="Average ((A+B)/2)", width=160,
                         label="Mode", tag=self.op_id)
            dpg.add_slider_float(label="Opacity", tag=self.opacity_id,
                                 default_value=1.0, min_value=0.0, max_value=1.0, width=160)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Combined Out")

    def match_dimensions(self, primary, secondary):
        """Force secondary to match primary in size and channel count."""
        if secondary is None: return primary

        h, w = primary.shape[:2]
        h2, w2 = secondary.shape[:2]

        if (h, w) != (h2, w2):
            secondary = cv2.resize(secondary, (w, h), interpolation=cv2.INTER_LINEAR)

        if len(primary.shape) == 3 and len(secondary.shape) == 2:
            secondary = np.dstack((secondary, secondary, secondary))
        elif len(primary.shape) == 2 and len(secondary.shape) == 3:
            secondary = np.mean(secondary, axis=2)

        return secondary

    @staticmethod
    def _to_rgb3(img):
        """Ensure image is float32 RGB with 3 channels."""
        img = img.astype(np.float32)
        if img.ndim == 2:
            img = np.dstack((img, img, img))
        return img

    @staticmethod
    def _lab_swap(img_a, img_b, swap_lightness=False):
        """
        Blend using LAB colour space.
        swap_lightness=False → keep A lightness + B colour  (Luminosity mode)
        swap_lightness=True  → keep B lightness + A colour  (Color mode)
        Returns float32 [0,1].
        """
        a8 = (np.clip(img_a, 0, 1) * 255).astype(np.uint8)
        b8 = (np.clip(img_b, 0, 1) * 255).astype(np.uint8)
        lab_a = cv2.cvtColor(a8, cv2.COLOR_RGB2Lab).astype(np.float32)
        lab_b = cv2.cvtColor(b8, cv2.COLOR_RGB2Lab).astype(np.float32)
        out = lab_a.copy()
        if swap_lightness:
            # Color mode: lightness from A, colour from B
            out[:, :, 1] = lab_b[:, :, 1]
            out[:, :, 2] = lab_b[:, :, 2]
        else:
            # Luminosity mode: lightness from B, colour from A
            out[:, :, 0] = lab_b[:, :, 0]
        out8 = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out8, cv2.COLOR_Lab2RGB).astype(np.float32) / 255.0

    def _blend(self, img_a, img_b, mode):
        """Apply blend mode and return float32 result (no opacity applied yet)."""
        eps = 1e-6
        a, b = img_a, img_b

        if mode == "Add (A + B)":
            return np.clip(a + b, 0, 1)
        elif mode == "Subtract (A - B)":
            return np.clip(a - b, 0, 1)
        elif mode == "Multiply (A * B)":
            return a * b
        elif mode == "Divide (A / B)":
            return np.clip(a / (b + eps), 0, 1)
        elif mode == "Average ((A+B)/2)":
            return (a + b) * 0.5
        elif mode == "Difference (|A-B|)":
            return np.abs(a - b)
        elif mode == "Screen":
            return 1.0 - (1.0 - a) * (1.0 - b)
        elif mode == "Overlay":
            return np.where(a < 0.5,
                            2.0 * a * b,
                            1.0 - 2.0 * (1.0 - a) * (1.0 - b))
        elif mode == "Soft Light":
            # Pegtop formula — matches Photoshop closely
            return (1.0 - 2.0 * b) * a * a + 2.0 * b * a
        elif mode == "Hard Light":
            return np.where(b < 0.5,
                            2.0 * a * b,
                            1.0 - 2.0 * (1.0 - a) * (1.0 - b))
        elif mode == "Vivid Light":
            return np.where(b < 0.5,
                            np.clip(1.0 - (1.0 - a) / (2.0 * b + eps), 0, 1),
                            np.clip(a / (2.0 * (1.0 - b) + eps), 0, 1))
        elif mode == "Color Dodge":
            return np.clip(a / (1.0 - b + eps), 0, 1)
        elif mode == "Color Burn":
            return np.clip(1.0 - (1.0 - a) / (b + eps), 0, 1)
        elif mode == "Linear Burn":
            return np.clip(a + b - 1.0, 0, 1)
        elif mode == "Max (Lighten)":
            return np.maximum(a, b)
        elif mode == "Min (Darken)":
            return np.minimum(a, b)
        elif mode == "Exclusion":
            return a + b - 2.0 * a * b
        elif mode == "Luminosity":
            a3 = self._to_rgb3(a)
            b3 = self._to_rgb3(b)
            return self._lab_swap(a3, b3, swap_lightness=False)
        elif mode == "Color":
            a3 = self._to_rgb3(a)
            b3 = self._to_rgb3(b)
            return self._lab_swap(a3, b3, swap_lightness=True)

        return a  # fallthrough

    def process(self, img_a, img_b, img_c=None):
        if img_a is None: return img_b
        if img_b is None: return img_a

        try:
            img_b = self.match_dimensions(img_a, img_b)
        except Exception:
            return img_a

        try:
            mode = dpg.get_value(self.op_id)
        except Exception:
            mode = "Average ((A+B)/2)"
        try:
            opacity = float(dpg.get_value(self.opacity_id))
        except Exception:
            opacity = 1.0  # old nodes loaded before opacity_id was added

        # 3-way average handled separately (needs C)
        if mode == "Average 3 ((A+B+C)/3)":
            if img_c is not None:
                try:
                    img_c = self.match_dimensions(img_a, img_c)
                except Exception:
                    img_c = None
            if img_c is not None:
                result = np.clip((img_a + img_b + img_c) / 3.0, 0, 1)
            else:
                result = (img_a + img_b) * 0.5
        else:
            result = self._blend(img_a, img_b, mode)

        # Apply opacity — lerp result back toward A
        if opacity < 1.0:
            result = opacity * result + (1.0 - opacity) * img_a

        return np.clip(result, 0, 1).astype(np.float32)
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
            dpg.add_combo(["Multiply (*)", "Divide (/)", "Add (+)", "Power (^)", "Threshold (>)"],
                          default_value="Multiply (*)", label="Mode", width=120, tag=self.op_id)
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