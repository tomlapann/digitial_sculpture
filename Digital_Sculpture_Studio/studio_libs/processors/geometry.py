import dearpygui.dearpygui as dpg
import numpy as np
from ..base import BaseNode

class ImageToPointCloudNode(BaseNode):
    """
    Image → Point Cloud
    -------------------
    Converts a 2D image into a 3D point cloud by treating pixel brightness
    as the Z (height) value.  Brighter pixels = taller points.

    COLOR FIELD INPUT:
    Connect a Color Image to the second input and each point carries the
    RGB color sampled from that image.  Use Color Field Blur to soften the
    color before sampling — each point then holds the zone color of its
    neighborhood rather than a single-pixel value.

    ALPHA INPUT:
    Connect any image to the Alpha input and its brightness is written as
    the alpha vertex property in the PLY file.  Blender reads this as the
    A channel of the vertex color attribute — wire it to an Attribute node
    set to the color attribute name, then pull the Alpha socket.
    Useful for: temporal variance (confidence), edge strength, distance
    from centre, or any per-point scalar you want to drive a shader with.

    PARAMETERS:
      Z-Height Scale    — multiplier for pixel brightness → Z depth.
      Color Field Blur  — Gaussian blur radius applied to the color image
                          before sampling.  0 = exact pixel color.
                          30–80 = soft color zones (recommended for PLY stacks).
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.color_id  = dpg.generate_uuid()
        self.alpha_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.height_id = dpg.generate_uuid()
        self.blur_id   = dpg.generate_uuid()
        self.count_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask (B&W → Z height)")

        with dpg.node_attribute(tag=self.color_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Color Image (optional)")

        with dpg.node_attribute(tag=self.alpha_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Alpha Source (optional)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Image → Point Cloud")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Z-Height Scale", default_value=1.0,
                min_value=0.0, max_value=10.0,
                width=140, tag=self.height_id
            )
            dpg.add_slider_float(
                label="Color Field Blur", default_value=0.0,
                min_value=0.0, max_value=120.0,
                width=140, tag=self.blur_id
            )
            dpg.add_text("  ^ 0=exact pixel, 30-80=zone color", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_text("Points: —", tag=self.count_id, color=[180, 220, 180, 200])

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("3D Geometry Out")

    def process(self, input_image, color_image=None, alpha_image=None):
        import cv2

        if input_image is None:
            return None

        z_scale    = dpg.get_value(self.height_id)
        blur_sigma = dpg.get_value(self.blur_id)

        # --- Brightness mask → Z ---
        img  = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        grid = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img
        h, w = grid.shape

        pixel_coords = np.argwhere(grid > 0.05)
        if len(pixel_coords) == 0:
            dpg.set_value(self.count_id, "Points: 0")
            return None

        ys = pixel_coords[:, 0]
        xs = pixel_coords[:, 1]
        zs = grid[ys, xs] * z_scale

        dpg.set_value(self.count_id, f"Points: {len(ys):,}")

        # --- Sample color ---
        if color_image is not None:
            col = np.clip(color_image, 0.0, 1.0).astype(np.float32)
            if col.shape[:2] != (h, w):
                col = cv2.resize(col, (w, h), interpolation=cv2.INTER_LINEAR)

            if blur_sigma > 0.0:
                col_u8  = (col * 255).astype(np.uint8)
                blurred = cv2.GaussianBlur(col_u8, (0, 0), blur_sigma)
                col     = blurred.astype(np.float32) / 255.0

            rs = (np.clip(col[ys, xs, 0], 0.0, 1.0) * 255).astype(np.uint8)
            gs = (np.clip(col[ys, xs, 1], 0.0, 1.0) * 255).astype(np.uint8)
            bs = (np.clip(col[ys, xs, 2], 0.0, 1.0) * 255).astype(np.uint8)
            has_color = True
        else:
            has_color = False

        # --- Sample alpha ---
        if alpha_image is not None:
            alp = np.clip(alpha_image, 0.0, 1.0).astype(np.float32)
            if alp.ndim == 3:
                alp = np.mean(alp[:, :, :3], axis=2)
            if alp.shape != (h, w):
                alp = cv2.resize(alp, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha_vals = np.clip(alp[ys, xs], 0.0, 1.0).astype(np.float32)
            has_alpha = True
        else:
            has_alpha = False

        # --- Assemble output array ---
        # (N,3) plain  |  (N,4) plain+alpha
        # (N,6) color  |  (N,7) color+alpha
        if has_color and has_alpha:
            return np.column_stack((xs, ys, zs, rs, gs, bs, alpha_vals))  # N,7
        elif has_color:
            return np.column_stack((xs, ys, zs, rs, gs, bs))              # N,6
        elif has_alpha:
            return np.column_stack((xs, ys, zs, alpha_vals))              # N,4
        else:
            return np.column_stack((xs, ys, zs))                          # N,3
