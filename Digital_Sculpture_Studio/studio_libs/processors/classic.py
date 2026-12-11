"""
Classic nodes — exact copies of earlier node versions, kept so old workspaces reproduce.

Edge Engine (Classic) is the Edge Engine as it was in April 2026 (commit 07abc72), before the
July rewrite changed its sliders and math. Workspaces saved with the old sliders
("Val 1  / Threshold", "Val 2  / Min Votes") load into this node automatically, so pieces like
callBack / callBack4 come out the way they did. It is a subclass of the current Edge Engine
only so the pipeline treats it the same way; every method here is the April code.
"""
import dearpygui.dearpygui as dpg
import cv2
import numpy as np
from .vision import EdgeFinderNode


class EdgeFinderClassicNode(EdgeFinderNode):
    """
    Edge Engine (Classic) — April 2026 behaviour.
    Modes: Canny (Val 1 = low, Val 2 = high), Sobel (Val 1 picks the kernel: >50 → 5, >150 → 7; output
    normalised to full range), Laplacian, Morph Gradient (Val 1 / 40 = passes), Neighbor Vote
    (Val 1 = noise floor, Val 2 = centre weight), Median Blur (Despeckle).
    Use this to reproduce old workspaces; use the current Edge Engine for new work.
    """

    def _on_mode_change(self, *a, **k):   # the current Edge Engine's menu callback expects this; nothing to show/hide here
        pass

    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mode_id = dpg.generate_uuid()
        
        self.param1_id = dpg.generate_uuid()
        self.param2_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        self.blur_passes_id = dpg.generate_uuid()

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_combo([
                "Canny (Clean Lines)",
                "Sobel (Gradients)",
                "Laplacian (Roughness)",
                "Morph Gradient (Outline)",
                "Neighbor Vote",
                "Median Blur (Despeckle)"
            ], label="Mode", default_value="Canny (Clean Lines)", width=160, tag=self.mode_id)

            dpg.add_slider_int(label="Val 1  / Threshold", default_value=100, max_value=255, width=120, tag=self.param1_id)
            dpg.add_slider_int(label="Val 2  / Min Votes", default_value=2,   max_value=255, width=120, tag=self.param2_id)
            # Pre-blur passes (0 = off): apply light blur before edge detection
            # to suppress noise and produce cleaner lines.
            dpg.add_slider_int(label="Pre-Blur Passes", default_value=0, min_value=0, max_value=5, width=120, tag=self.blur_passes_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Edges Out")

    def process(self, input_image):
        if input_image is None: return None
        
        try:
            mode = dpg.get_value(self.mode_id)
            p1 = dpg.get_value(self.param1_id)
            p2 = dpg.get_value(self.param2_id)
            
            # 1. PREPARE IMAGE
            img_uint8 = (input_image * 255).astype(np.uint8)

            # Optional pre-blur (suppress noise before edge detection)
            blur_passes = dpg.get_value(self.blur_passes_id)
            for _ in range(blur_passes):
                img_uint8 = cv2.GaussianBlur(img_uint8, (3, 3), 0)

            # Convert to Gray if 3 channels
            if len(img_uint8.shape) == 3 and img_uint8.shape[2] == 3:
                gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_uint8

            result = None

            # 2. RUN ALGORITHMS
            if mode == "Canny (Clean Lines)":
                result = cv2.Canny(gray, p1, p2)
                
            elif mode == "Sobel (Gradients)":
                # Ensure kernel is odd (1, 3, 5, 7)
                ksize = 3
                if p1 > 50: ksize = 5
                if p1 > 150: ksize = 7
                
                sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
                sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
                mag = cv2.magnitude(sobelx, sobely)
                result = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            elif mode == "Laplacian (Roughness)":
                # Laplacian doesn't take thresholds directly, uses kernel size
                # We map p1 to kernel size (must be odd)
                k = 1
                if p1 > 50: k = 3
                if p1 > 150: k = 5
                result = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
                result = np.absolute(result)
                result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            elif mode == "Morph Gradient (Outline)":
                kernel = np.ones((3,3), np.uint8)
                iter_count = max(1, int(p1 / 40))
                result = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel, iterations=iter_count)

            elif mode == "Neighbor Vote":
                # center × Val2  minus  sum of 8 neighbors.
                # Flat areas → result ≈ 0.  Edges → large positive or negative result.
                # Take absolute value, normalize, output as brightness.
                #
                # Val 1 = threshold (0-255): results below this are crushed to black.
                #         0 = show everything including noise. 10-30 = clean edges only.
                # Val 2 = center weight (1-255, default 8 = balanced Laplacian).
                #         8 = standard 8-neighbor Laplacian.
                #         Higher = more sensitive, more noise. Lower = softer result.
                g = gray.astype(np.float32)
                offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
                neighbor_sum = sum(
                    np.roll(np.roll(g, dy, axis=0), dx, axis=1)
                    for dy, dx in offsets
                )
                center_weight = float(max(1, p2))
                laplacian = np.abs(g * center_weight - neighbor_sum)
                # Threshold: crush noise floor to black, keep real edges
                laplacian = np.clip(laplacian - p1, 0, None)
                # Normalize to 0-255
                mx = laplacian.max()
                if mx > 0:
                    laplacian = (laplacian / mx * 255)
                result = laplacian.astype(np.uint8)

            elif mode == "Median Blur (Despeckle)":
                # Must be odd
                k = int(p1 / 30) * 2 + 1
                if k < 1: k = 1
                result = cv2.medianBlur(gray, k)

            # 3. OUTPUT
            if result is None:
                # Fallback if logic failed
                return input_image
                
            # Convert back to float 0.0-1.0 and stack to RGB
            float_res = result.astype(np.float32) / 255.0
            
            # If result is single channel, stack it to 3
            if len(float_res.shape) == 2:
                return np.dstack((float_res, float_res, float_res))
            return float_res

        except Exception as e:
            # DEBUG: Print error to terminal so we know why it failed
            print(f"EDGE NODE ERROR: {e}")
            # Return a blank black image so the viewer updates (stops showing stale data)
            h, w = input_image.shape[:2]
            return np.zeros((h, w, 3), dtype=np.float32)
