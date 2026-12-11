import dearpygui.dearpygui as dpg
import numpy as np
import cv2
import os
import time
from collections import deque
from ..base import BaseNode


# =============================================================================
# COMPOSITING TOOLS
# Tools in this file combine, blend, or accumulate image data
# for use in photo composite workflows.
# =============================================================================


class EdgeMagAccumulatorNode(BaseNode):
    """
    Edge-Magnitude Weighted Accumulator
    ------------------------------------
    Converts a sequence of frames into a single composite image by
    accumulating pixel contributions over time, weighted by brightness
    and edge strength.

    HOW IT WORKS:
      For each incoming frame:
        1. Sobel edge detection is run on the image.
        2. Each pixel is checked against the Threshold value.
           - Bright pixels (above threshold) ADD to the buffer.
           - Dark pixels (below threshold) SUBTRACT from the buffer.
        3. Pixels that fall on a detected edge are amplified by
           the Edge Boost multiplier before being added.
        4. The accumulated buffer is normalized to 0-1 and output.

    WORKFLOW:
      1. Connect a VideoLoader or ImageSequence node to the input.
      2. Click "Reset Accumulator" to clear any previous result.
      3. Use the VideoLoader's Batch mode (or press play) to feed frames.
      4. Watch the composite build in a connected Viewer node.
      5. When satisfied, save via a PLY Exporter or screenshot.

    PARAMETERS:
      Threshold  - Brightness cutoff (0.0-1.0). Pixels above this add
                   to the image; pixels below subtract. Lower values
                   let more of the image contribute positively.
      Edge Boost - How strongly edge pixels are amplified (1-20x).
                   Higher values make edge structure dominate the result.
      Add Factor - Scale of the positive (bright pixel) contribution.
      Sub Factor - Scale of the negative (dark pixel) contribution.
                   Raising Sub Factor relative to Add Factor darkens
                   the composite and suppresses flat areas.
    """

    def build_ui(self):
        # --- Attribute/pin IDs ---
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()

        # --- Control widget IDs ---
        self.threshold_id = dpg.generate_uuid()
        self.edge_scale_id = dpg.generate_uuid()
        self.add_factor_id = dpg.generate_uuid()
        self.sub_factor_id = dpg.generate_uuid()
        self.norm_id        = dpg.generate_uuid()
        self.floor_on_id    = dpg.generate_uuid()
        self.floor_level_id = dpg.generate_uuid()
        self.reset_id       = dpg.generate_uuid()
        self.info_id        = dpg.generate_uuid()

        # INPUT PIN
        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        # CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Edge-Mag Accumulator")
            dpg.add_separator()

            # Threshold: maps directly to the original's 'threshold' (0-255 -> 0.0-1.0)
            dpg.add_slider_float(
                label="Threshold",
                default_value=0.2,
                min_value=0.0, max_value=1.0,
                width=140,
                tag=self.threshold_id
            )

            # Edge Boost: original 'edgeScalingFactor' (default 7.0)
            dpg.add_slider_float(
                label="Edge Boost",
                default_value=7.0,
                min_value=1.0, max_value=20.0,
                width=140,
                tag=self.edge_scale_id
            )

            # Add Factor: original 'additionFactor' (default 0.1)
            dpg.add_slider_float(
                label="Add Factor",
                default_value=0.1,
                min_value=0.0, max_value=1.0,
                width=140,
                tag=self.add_factor_id
            )

            # Sub Factor: original 'subtractionFactor' (default 0.7)
            dpg.add_slider_float(
                label="Sub Factor",
                default_value=0.7,
                min_value=0.0, max_value=1.0,
                width=140,
                tag=self.sub_factor_id
            )

            dpg.add_checkbox(label="Normalize (to max)", tag=self.norm_id,
                             default_value=True)
            dpg.add_checkbox(label="Min Signal Floor", tag=self.floor_on_id,
                             default_value=False)
            dpg.add_slider_float(
                label="Min Signal", default_value=0.05,
                min_value=0.001, max_value=1.0,
                width=140, tag=self.floor_level_id
            )
            dpg.add_text("  ^ muted windows output black", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_button(
                label="Reset Accumulator",
                tag=self.reset_id,
                callback=self.reset
            )
            # Live frame counter so the user can see accumulation progress
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        # OUTPUT PIN
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        # Internal accumulation state
        self._accumulator = None   # float32 numpy array, shape (H, W)
        self._frame_count = 0

    # ------------------------------------------------------------------
    def reset(self, sender=None, data=None):
        """Clear the accumulation buffer and reset the frame counter."""
        self._accumulator = None
        self._frame_count = 0
        self._last_output = None
        dpg.set_value(self.info_id, "Frames: 0")

    # ------------------------------------------------------------------
    def process(self, input_image):
        """
        Accumulate one frame into the composite buffer and return
        the current normalized result.
        """
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return None   # cache in app.py handles non-advancing; this is a miss

        # 1. CONVERT TO GRAYSCALE BRIGHTNESS (float32, 0.0-1.0)
        #    Matches the original's use of Processing's brightness() function.
        if len(input_image.shape) == 3:
            gray = np.mean(input_image, axis=2).astype(np.float32)
        else:
            gray = input_image.astype(np.float32)

        h, w = gray.shape

        # 2. INITIALIZE ACCUMULATOR
        #    Start at 0.5 (neutral mid-grey), matching the original's
        #    pixelData initialized to 128.
        if self._accumulator is None or self._accumulator.shape != (h, w):
            self._accumulator = np.full((h, w), 0.5, dtype=np.float32)
            self._frame_count = 0

        # 3. SOBEL EDGE DETECTION
        #    Replicates the manual Sobel loop in the original sketch using
        #    OpenCV (same algorithm, far faster in Python).
        gray_uint8 = (gray * 255).astype(np.uint8)
        sobel_x = cv2.Sobel(gray_uint8, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_uint8, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        # Normalize edge magnitude to 0-1 range
        edge_mag = (edge_mag / 1020.0).clip(0.0, 1.0)   # max Sobel ~1020 for uint8

        # 4. READ UI PARAMETERS
        threshold   = dpg.get_value(self.threshold_id)
        edge_scale  = dpg.get_value(self.edge_scale_id)
        add_factor  = dpg.get_value(self.add_factor_id)
        sub_factor  = dpg.get_value(self.sub_factor_id)

        # 5. BUILD CONTRIBUTION MAP
        #    Bright pixels (above threshold) contribute positively.
        #    Dark pixels (below threshold) contribute negatively.
        effect = np.where(gray > threshold, add_factor, -sub_factor)

        #    Edge pixels are scaled up by edge_scale; flat pixels use 1.0.
        #    Use a small minimum threshold to suppress JPEG/noise artifacts —
        #    any gradient below 2% is treated as flat (no boost).
        edge_multiplier = np.where(edge_mag > 0.02, edge_scale, 1.0)

        delta = gray * effect * edge_multiplier

        # 6. ACCUMULATE
        self._accumulator += delta
        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        # 7. SAFETY — clamp accumulator to prevent NaN/Inf after many frames.
        #    float32 can overflow with large frame counts; clipping keeps it stable.
        self._accumulator = np.clip(self._accumulator, -1e6, 1e6)
        # Replace any NaN or Inf that slipped through with 0.
        self._accumulator = np.nan_to_num(self._accumulator, nan=0.0,
                                          posinf=1e6, neginf=-1e6)

        # 8. OUTPUT
        # Normalize (default): stretch current min-max to [0,1] each frame so
        # relative edge strength is always visible regardless of frame count.
        # Clamp (unchecked): absolute accumulated values — saturates to
        # binary quickly; only useful for very small add/sub factors.
        use_norm    = dpg.get_value(self.norm_id)
        use_floor   = dpg.get_value(self.floor_on_id)
        floor_level = float(dpg.get_value(self.floor_level_id))

        if use_norm:
            acc_max = float(self._accumulator.max())
            if use_floor and acc_max < floor_level:
                # Window was too muted to have meaningful edges — output black
                normalized = np.zeros_like(self._accumulator)
            elif acc_max > 0:
                normalized = self._accumulator / acc_max
            else:
                normalized = np.zeros_like(self._accumulator)
        else:
            normalized = np.clip(self._accumulator, 0.0, 1.0)

        # Stack grayscale to RGB so it flows into the rest of the pipeline
        return np.dstack((normalized, normalized, normalized)).astype(np.float32)


class DecayAccumulatorNode(BaseNode):
    """
    Decay Accumulator
    -----------------
    Blends a sequence of frames into one composite image using
    exponential decay.  Each incoming frame mixes into a running
    buffer according to:

        result = accumulated * Decay + current * (1 - Decay)

    KEY DIFFERENCE FROM TIME GHOST:
      Time Ghost initialises from the FIRST FRAME, making it good for
      real-time ghosting/trail effects.
      Decay Accumulator initialises from BLACK, so every frame burns
      in gradually and early frames contribute less than late ones.
      This is better suited to batch compositing where you want a
      smooth blend across an entire sequence.

    ORIGINAL NOTE:
      The source sketch also defined an 'accumulationFactor' with
      keyboard shortcuts, but it was never wired into the processing
      loop — only Decay Factor actually affects the result.

    TYPICAL WORKFLOW:
      1. Connect a Video Loader or Image Sequence to the input.
      2. Set Decay Factor (0.95 = slow burn / long memory,
                           0.5  = fast blend / short memory).
      3. Click 'Reset to Black' to clear any previous accumulation.
      4. Run a batch (or play the video) to feed frames through.
      5. Connect the output to Image Exporter to save the result.

    PARAMETERS:
      Decay Factor — how much of the old accumulation survives each
                     frame.  0.95 means 95 % of history + 5 % new.
                     Higher = slower burn, more frames needed.
                     Lower  = faster blend, earlier frames fade.
    """

    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.decay_id     = dpg.generate_uuid()
        self.direction_id = dpg.generate_uuid()
        self.reset_id     = dpg.generate_uuid()
        self.info_id      = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Decay Accumulator")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Decay Factor",
                default_value=0.95,
                min_value=0.0, max_value=0.99,
                width=140, tag=self.decay_id
            )
            dpg.add_combo(
                ["Decay to Black", "Decay to White"],
                default_value="Decay to Black",
                label="Direction", width=140, tag=self.direction_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Accumulated Out")

        self._accumulator  = None
        self._frame_count  = 0

    # ------------------------------------------------------------------

    def _init_value(self, shape):
        """Return a black or white starting canvas depending on Direction toggle."""
        if dpg.get_value(self.direction_id) == "Decay to White":
            return np.ones(shape, dtype=np.float32)
        return np.zeros(shape, dtype=np.float32)

    def reset(self, sender=None, data=None):
        self._accumulator = None
        self._frame_count = 0
        self._last_output = None
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return None   # cache in app.py handles non-advancing; this is a miss

        img = np.clip(input_image.astype(np.float32), 0.0, 1.0)

        if self._accumulator is None or self._accumulator.shape != img.shape:
            self._accumulator = self._init_value(img.shape)
            self._frame_count  = 0

        decay = dpg.get_value(self.decay_id)

        # Same formula for both directions:
        #   result = accumulated * decay + current * (1 - decay)
        # Decay to Black: resting state is 0 — dark areas burn in, bright fade out.
        # Decay to White: resting state is 1 — bright areas return to white,
        #                 dark edges/marks accumulate and slowly fade back.
        self._accumulator = self._accumulator * decay + img * (1.0 - decay)
        self._accumulator = np.clip(self._accumulator, 0.0, 1.0)

        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        return self._accumulator.copy()


class RandomTileBlendNode(BaseNode):
    """
    Random Tile Blend
    -----------------
    Breaks the input image into randomly-sized rectangular tiles and
    reassembles them into a mosaic.  Each tile is sampled from the
    corresponding position in the source, so the content is preserved
    but the texture becomes fragmented and irregular.

    Tile sizes are drawn from a Gaussian (bell-curve) distribution
    centred on Mean Size.  Tiles are randomly oriented — some are wider
    than tall, some taller than wide — controlled by the Aspect Ratio.

    HOW IT WORKS:
      A grid is scanned at Mean Size intervals.  At each grid cell a
      tile of random Gaussian size is sampled from the source at that
      position and painted onto the result canvas.  Larger tiles overlap
      neighbouring cells, creating a layered patchwork effect.
      The result is recalculated fresh every time a new frame arrives.

    WORKFLOW:
      1. Connect any image source to the input.
      2. Adjust Mean Size — larger = fewer, bigger tiles.
      3. Adjust Std Dev — larger = more size variation between tiles.
      4. Aspect Ratio controls how stretched tiles can be (1.0 = square).
      5. Connect output to a Viewer or exporter.

    PARAMETERS:
      Mean Tile Size — average tile side length in pixels.
      Std Dev        — spread of the Gaussian size distribution.
      Aspect Ratio   — maximum elongation of a tile (width:height or height:width).
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mean_id   = dpg.generate_uuid()
        self.std_id    = dpg.generate_uuid()
        self.aspect_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Random Tile Blend")
            dpg.add_separator()
            dpg.add_slider_int(
                label="Mean Tile Size",
                default_value=40,
                min_value=4, max_value=300,
                width=140, tag=self.mean_id
            )
            dpg.add_slider_float(
                label="Std Dev",
                default_value=10.0,
                min_value=0.0, max_value=100.0,
                width=140, tag=self.std_id
            )
            dpg.add_slider_float(
                label="Aspect Ratio",
                default_value=2.0,
                min_value=1.0, max_value=6.0,
                width=140, tag=self.aspect_id
            )

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Mosaic Out")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        mean_size = max(4, dpg.get_value(self.mean_id))
        std_dev   = max(0.0, dpg.get_value(self.std_id))
        aspect    = max(1.0, dpg.get_value(self.aspect_id))

        result = np.zeros_like(img)

        # Scan a grid at mean_size intervals; at each cell place a random-sized tile
        x = 0
        while x < w:
            y = 0
            while y < h:
                # Gaussian tile size
                size = max(2, int(abs(np.random.normal(mean_size, std_dev)) + 1))

                # Random orientation: landscape or portrait
                if np.random.random() > 0.5:
                    tw, th = int(size * aspect), size
                else:
                    tw, th = size, int(size * aspect)

                # Sample and paste bounds (clamped to image edges)
                x1 = min(x + tw, w)
                y1 = min(y + th, h)
                sx1 = min(x, w - 1)
                sy1 = min(y, h - 1)
                sx2 = min(sx1 + (x1 - x), w)
                sy2 = min(sy1 + (y1 - y), h)

                tile = img[sy1:sy2, sx1:sx2]
                ph, pw = tile.shape[:2]
                if ph > 0 and pw > 0:
                    result[y:y + ph, x:x + pw] = tile

                y += mean_size
            x += mean_size

        return result


class GroupedBlendNode(BaseNode):
    """
    Rolling Average
    ---------------
    Keeps a sliding window of the last N frames and outputs their average
    on every single frame — like a moving average filter in time.

    HOW IT WORKS:
      Each incoming frame is added to a rolling buffer. The oldest frame
      is dropped when the buffer exceeds Window Size. The output is the
      equal-weight average of all frames currently in the buffer.

      This gives you a temporally smoothed image that updates continuously,
      not in batches. A small window = subtle smoothing. A large window =
      heavy ghosting/averaging where fast motion blurs away and slow
      persistent structure builds up.

    TYPICAL USES:
      • Smooth out noise and flicker across frames.
      • "See through" fast movement — only things that stay still survive.
      • Feed into an accumulator for a pre-smoothed signal.

    PARAMETERS:
      Window Size — how many frames to average together (2–200).
                    2 = almost no smoothing. 30 = strong averaging.
                    Changes take effect immediately — no reset needed.

    RESET BUFFER — clears all stored frames and starts fresh.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.group_id  = dpg.generate_uuid()
        self.reset_id  = dpg.generate_uuid()
        self.info_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Rolling Average")
            dpg.add_separator()
            dpg.add_slider_int(
                label="Window Size",
                default_value=10,
                min_value=2, max_value=200,
                width=140, tag=self.group_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset Buffer", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0/10", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Averaged Out")

        self._buffer = deque()

    def reset(self, sender=None, data=None):
        self._buffer.clear()
        self._last_output = None
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        window = dpg.get_value(self.group_id)

        # Drop frames that no longer match current resolution
        if self._buffer and self._buffer[0].shape != img.shape:
            self._buffer.clear()

        self._buffer.append(img)
        while len(self._buffer) > window:
            self._buffer.popleft()

        dpg.set_value(self.info_id, f"Frames: {len(self._buffer)}/{window}")

        # Equal-weight average across all buffered frames
        result = np.mean(np.stack(list(self._buffer), axis=0), axis=0)
        return np.clip(result, 0.0, 1.0).astype(np.float32)


class EdgeScrollNode(BaseNode):
    """
    Edge Scroll Composite
    ---------------------
    Builds a wide horizontal composite by shifting each incoming frame
    one pixel to the right and blending it in using edge-based logic.
    Edge pixels (those on the boundary between bright and dark areas) are
    strongly blended in; non-edge areas are gently pushed back toward the
    background color.  An optional Decay factor slowly fades the whole
    canvas each frame, giving older content a ghostly quality.

    Two modes determine what counts as an "edge":
      Black Edge Focus — dark pixels on the edge of dark regions accumulate.
      White Edge Focus — bright pixels on the edge of bright regions accumulate.

    HOW IT WORKS:
      1. The canvas is initialized (white or black, matching the mode).
      2. Each incoming frame is blurred, then the edge mask is extracted
         using morphological operations.
      3. Edge pixels blend strongly toward the target color (Edge Blend).
      4. Non-edge pixels blend softly in the opposite direction (Non-Edge).
      5. The canvas shifts 1px right each frame.  When the max scroll
         distance is reached, the scroll stops and the canvas is final.

    PARAMETERS:
      Mode             — Black Edge Focus or White Edge Focus.
      Blur Radius      — pre-blur applied to the source before edge detection.
      Edge Blend       — strength of blending at detected edges (0-1).
      Non-Edge Blend   — strength of blending away from edges (0-1).
      Decay            — how much the canvas fades each frame (0.95-1.0).
      Max Scroll (px)  — how far (in pixels) the content shifts before stopping.
    """

    def build_ui(self):
        self.input_id       = dpg.generate_uuid()
        self.output_id      = dpg.generate_uuid()
        self.mode_id        = dpg.generate_uuid()
        self.color_id       = dpg.generate_uuid()
        self.blur_id        = dpg.generate_uuid()
        self.thresh_id      = dpg.generate_uuid()
        self.below_id       = dpg.generate_uuid()
        self.edge_str_id    = dpg.generate_uuid()
        self.nonedge_id     = dpg.generate_uuid()
        self.decay_id       = dpg.generate_uuid()
        self.gradient_id    = dpg.generate_uuid()
        self.max_scroll_id  = dpg.generate_uuid()
        self.no_shift_id    = dpg.generate_uuid()
        self.step_toggle_id = dpg.generate_uuid()
        self.step_size_id   = dpg.generate_uuid()
        self.step_dir_id    = dpg.generate_uuid()
        self.sample_x_id    = dpg.generate_uuid()
        self.section_w_id   = dpg.generate_uuid()
        self.reset_id       = dpg.generate_uuid()
        self.info_id        = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Edge Scroll Composite")
            dpg.add_separator()
            dpg.add_combo(
                ["Black Edge Focus", "White Edge Focus"],
                default_value="White Edge Focus",
                width=160, tag=self.mode_id
            )
            dpg.add_checkbox(label="Color Mode", default_value=False, tag=self.color_id)
            dpg.add_slider_float(
                label="Threshold",
                default_value=0.5,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_checkbox(
                label="Below Threshold",
                default_value=False,
                tag=self.below_id
            )
            dpg.add_slider_int(
                label="Blur Radius",
                default_value=2,
                min_value=0, max_value=10,
                width=140, tag=self.blur_id
            )
            dpg.add_slider_float(
                label="Edge Blend",
                default_value=0.15,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.edge_str_id
            )
            dpg.add_slider_float(
                label="Erase (0=keep history)",
                default_value=0.0,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.nonedge_id
            )
            dpg.add_slider_float(
                label="Fade (0=none)",
                default_value=0.0,
                min_value=0.0, max_value=0.1,
                width=140, tag=self.decay_id
            )
            dpg.add_slider_float(
                label="Typewriter Gradient",
                default_value=0.0,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.gradient_id
            )
            dpg.add_slider_int(
                label="Max Scroll (frames)",
                default_value=100,
                min_value=1, max_value=2000,
                width=140, tag=self.max_scroll_id
            )
            dpg.add_checkbox(
                label="No Shift (blend in place)",
                default_value=False,
                tag=self.no_shift_id
            )
            dpg.add_separator()
            dpg.add_slider_int(
                label="Sample Pos",
                default_value=0,
                min_value=0, max_value=4000,
                width=140, tag=self.sample_x_id
            )
            dpg.add_slider_int(
                label="Section Size",
                default_value=1920,
                min_value=1, max_value=4000,
                width=140, tag=self.section_w_id
            )
            dpg.add_checkbox(
                label="Sample Step",
                default_value=False,
                tag=self.step_toggle_id
            )
            dpg.add_slider_int(
                label="Step Size (px)",
                default_value=5,
                min_value=1, max_value=200,
                width=140, tag=self.step_size_id
            )
            dpg.add_combo(
                label="Direction",
                items=["Right", "Left", "Down", "Up"],
                default_value="Right",
                width=100, tag=self.step_dir_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset Canvas", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Scroll: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Scroll Composite Out")

        self._canvas       = None
        self._offset       = 0
        self._start_frame  = None   # frame index when canvas was first built
        self._current_sample = None  # kept for non-step drift mode

    def reset(self, sender=None, data=None):
        self._canvas         = None
        self._offset         = 0
        self._start_frame    = None
        self._current_sample = None
        self._last_output    = None
        dpg.set_value(self.info_id, "Scroll: 0")

    def process(self, input_image):
        if input_image is None:
            return self._canvas
        if not BaseNode._advancing:
            return self._canvas

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        mode       = dpg.get_value(self.mode_id)
        blur_r     = dpg.get_value(self.blur_id)
        thresh     = dpg.get_value(self.thresh_id)
        below      = dpg.get_value(self.below_id)
        edge_str   = dpg.get_value(self.edge_str_id)
        nonedge    = dpg.get_value(self.nonedge_id)
        decay      = dpg.get_value(self.decay_id)
        gradient   = dpg.get_value(self.gradient_id)
        max_scroll = dpg.get_value(self.max_scroll_id)
        no_shift   = dpg.get_value(self.no_shift_id)
        use_step   = dpg.get_value(self.step_toggle_id)
        step_size  = dpg.get_value(self.step_size_id)
        step_dir   = dpg.get_value(self.step_dir_id)
        use_color  = dpg.get_value(self.color_id)
        section_sz = dpg.get_value(self.section_w_id)

        # Single direction dropdown encodes both axis and forward/back
        vertical   = step_dir in ("Down", "Up")
        go_forward = step_dir in ("Right", "Down")

        # ── Determine sample position and canvas draw position ──

        if use_step:
            # Lock draw position to the actual frame index so it can never
            # drift even if the pipeline drops or skips frames.
            if self._start_frame is None:
                self._start_frame = BaseNode._current_frame
            relative     = BaseNode._current_frame - self._start_frame
            pixel_travel = relative * step_size
            # canvas_travel not yet computed here — use max_scroll * step_size directly
            max_px = max_scroll * step_size
            if go_forward:
                draw_pos = min(pixel_travel, max_px)
            else:
                draw_pos = max(max_px - pixel_travel, 0)
            sample_pos = draw_pos
        else:
            self._start_frame = None
            sample_pos = dpg.get_value(self.sample_x_id)
            draw_pos   = self._offset

        # In step mode max_scroll is a frame count; convert to pixels so the
        # canvas is wide enough to hold every frame's contribution.
        # In non-step mode max_scroll is already in pixels (1px shift per frame).
        # no_shift = blend in place: draw pos never moves, so no extra canvas space needed.
        if no_shift:
            canvas_travel = 0
        elif use_step:
            canvas_travel = max_scroll * step_size
        else:
            canvas_travel = max_scroll

        # ── Extract source strip ──
        if vertical:
            section_sz = min(section_sz, h)
            y0 = max(0, min(sample_pos, h - section_sz))
            y1 = min(y0 + section_sz, h)
            src_strip      = img[y0:y1, :, :]
            strip_sz       = src_strip.shape[0]
            expected_shape = (strip_sz + canvas_travel, w, 3)
        else:
            section_sz = min(section_sz, w)
            x0 = max(0, min(sample_pos, w - section_sz))
            x1 = min(x0 + section_sz, w)
            src_strip      = img[:, x0:x1, :]
            strip_sz       = src_strip.shape[1]
            expected_shape = (h, strip_sz + canvas_travel, 3)

        if strip_sz == 0:
            return self._canvas

        # Initialise canvas on first frame or when size changes
        if self._canvas is None or self._canvas.shape != expected_shape:
            bg = 1.0 if mode == "Black Edge Focus" else 0.0
            self._canvas     = np.full(expected_shape, bg, dtype=np.float32)
            self._offset     = 0
            self._start_frame = BaseNode._current_frame   # anchor step to this frame

        # Pre-blur
        src_uint8 = (src_strip * 255).astype(np.uint8)
        if blur_r > 0:
            k = blur_r * 2 + 1
            src_uint8 = cv2.GaussianBlur(src_uint8, (k, k), 0)
        src_f = src_uint8.astype(np.float32) / 255.0

        # Edge detection on the strip
        brightness = np.mean(src_f[:, :, :3], axis=2)
        if below:
            bin_mask = (brightness < thresh).astype(np.uint8)
        else:
            bin_mask = (brightness >= thresh).astype(np.uint8)
        eroded    = cv2.erode(bin_mask, np.ones((3, 3), np.uint8), iterations=1)
        edge_mask = ((bin_mask == 1) & (eroded == 0)).astype(np.float32)
        edge_mask_3 = np.dstack([edge_mask] * 3)

        if mode == "White Edge Focus":
            target_color, away_color = 1.0, 0.0
        else:
            target_color, away_color = 0.0, 1.0

        # ── Paste strip into canvas at draw_pos ──
        if vertical:
            cy0 = draw_pos
            cy1 = min(cy0 + strip_sz, self._canvas.shape[0])
            pw  = cy1 - cy0
            if pw <= 0:
                return np.clip(self._canvas, 0.0, 1.0)
            canvas_slice = self._canvas[cy0:cy1, :, :]
            src_slice    = src_f[:pw, :, :]
            edge_slice   = edge_mask_3[:pw, :, :]
        else:
            cx0 = draw_pos
            cx1 = min(cx0 + strip_sz, self._canvas.shape[1])
            pw  = cx1 - cx0
            if pw <= 0:
                return np.clip(self._canvas, 0.0, 1.0)
            canvas_slice = self._canvas[:, cx0:cx1, :]
            src_slice    = src_f[:, :pw, :]
            edge_slice   = edge_mask_3[:, :pw, :]

        # Safety: pw could be 0 if draw_pos is at the very edge of the canvas
        if pw <= 0:
            return np.clip(self._canvas, 0.0, 1.0)

        # Typewriter gradient: blend strength ramps from 0 (trailing edge,
        # "locked" content) to 1 (leading edge, "typing zone") across the
        # paste window.  At gradient=0 the strength is uniform (current
        # behaviour).  At gradient=1 only the leading edge has full effect
        # and pixels progressively lock as they move away from the head.
        ramp = np.linspace(0.0, 1.0, pw, dtype=np.float32)
        if not go_forward:
            ramp = ramp[::-1].copy()
        # effective strength = lerp(1, ramp, gradient)
        strength = 1.0 - gradient * (1.0 - ramp)   # 1.0 everywhere when gradient=0

        if vertical:
            # (pw,) → (pw, 1, 1) to broadcast with (pw, W, 3)
            s = strength[:, np.newaxis, np.newaxis]
        else:
            # (pw,) → (1, pw, 1) to broadcast with (H, pw, 3)
            s = strength[np.newaxis, :, np.newaxis]

        eff_edge   = edge_str * s
        eff_nonedge = nonedge  * s

        is_edge = edge_slice > 0

        if use_color:
            blended = np.where(
                is_edge,
                canvas_slice * (1.0 - eff_edge) + src_slice * eff_edge,
                canvas_slice
            ).astype(np.float32)
        else:
            blended = np.where(
                is_edge,
                canvas_slice * (1.0 - eff_edge) + target_color * eff_edge,
                canvas_slice
            ).astype(np.float32)

        # Erase: non-edge areas drift back toward background (0 = leave alone)
        if nonedge > 0:
            blended = np.where(
                is_edge,
                blended,
                blended * (1.0 - eff_nonedge) + away_color * eff_nonedge
            ).astype(np.float32)

        if vertical:
            self._canvas[cy0:cy1, :, :] = blended
        else:
            self._canvas[:, cx0:cx1, :] = blended

        # Fade: 0 = no fade, higher = canvas dims each frame
        if decay > 0:
            self._canvas *= (1.0 - decay)

        # Non-step mode: canvas drifts 1px per frame. Step mode tracks its
        # own position via _current_sample so _offset isn't used.
        if not use_step and not no_shift and self._offset < max_scroll:
            self._offset += 1

        dpg.set_value(self.info_id,
                      f"pos={draw_pos}/{max_scroll}  src={sample_pos}")
        return np.clip(self._canvas, 0.0, 1.0)


class MaskStackNode(BaseNode):
    """
    Mask Stack
    ----------
    Accumulates a softly-evolving composite starting from a white canvas.
    Pixels at the edges of bright regions are gradually darkened with a
    radial gradient; surrounded non-edge pixels gently drift back toward
    white.  The result is an organic, gradient-softened mask that builds
    up over a sequence of frames.

    HOW IT WORKS:
      For each incoming frame (lightly blurred):
        1. Pixels above Threshold are "white pixels".
        2. White pixels that border a darker neighbor are "edge pixels".
        3. A gradient darkening effect (controlled by Add and Radius) is
           applied to the canvas around every edge pixel.
        4. Non-edge white pixels: the canvas is nudged back toward white
           by the Sub factor, so flat bright areas stay clean.

    WORKFLOW:
      1. Connect a thresholded or masked image sequence to the input.
      2. Click "Reset to White" and run a batch.
      3. Watch the composite darken around edges while bright interiors
         stay light.

    PARAMETERS:
      Threshold        — brightness cutoff to define "white" pixels (0-1).
      Add (Darken)     — how aggressively edge pixels darken the canvas.
      Sub (Return)     — how quickly non-edge areas recover toward white.
      Gradient Radius  — how far the darkening effect spreads from an edge (px).
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.add_id      = dpg.generate_uuid()
        self.sub_id      = dpg.generate_uuid()
        self.radius_id   = dpg.generate_uuid()
        self.bg_color_id = dpg.generate_uuid()
        self.reset_id    = dpg.generate_uuid()
        self.info_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Mask Stack")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Threshold",
                default_value=0.39,   # 100/255 from original
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_float(
                label="Add (Darken)",
                default_value=0.08,
                min_value=0.0, max_value=0.5,
                width=140, tag=self.add_id
            )
            dpg.add_slider_float(
                label="Sub (Return)",
                default_value=0.02,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.sub_id
            )
            dpg.add_slider_float(
                label="Gradient Radius",
                default_value=12.0,
                min_value=1.0, max_value=50.0,
                width=140, tag=self.radius_id
            )
            dpg.add_separator()
            dpg.add_text("Background Color:")
            dpg.add_color_edit(
                default_value=(255, 255, 255, 255),
                tag=self.bg_color_id, width=140,
                no_alpha=True
            )
            dpg.add_button(label="Reset (use bg color)", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Mask Composite Out")

        self._composite   = None
        self._frame_count = 0

    def _bg_color(self):
        """Return background color as float32 RGB (0-1) from the color picker."""
        rgba = dpg.get_value(self.bg_color_id)  # [R, G, B, A] 0-255
        return np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)

    def reset(self, sender=None, data=None):
        self._composite   = None
        self._frame_count = 0
        self._last_output = None
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return self._composite
        if not BaseNode._advancing:
            return self._composite

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        # Initialise composite to background color on first frame
        if self._composite is None or self._composite.shape[:2] != (h, w):
            bg = self._bg_color()
            self._composite = np.tile(bg, (h, w, 1)).astype(np.float32)
            self._frame_count = 0

        thresh  = dpg.get_value(self.thresh_id)
        add     = dpg.get_value(self.add_id)
        sub     = dpg.get_value(self.sub_id)
        radius  = max(dpg.get_value(self.radius_id), 1.0)

        # Apply 1-pixel blur to source (matching original)
        img_uint8 = (img * 255).astype(np.uint8)
        blurred   = cv2.GaussianBlur(img_uint8, (3, 3), 0).astype(np.float32) / 255.0

        brightness = np.mean(blurred[:, :, :3], axis=2)  # (H, W)

        # White mask: pixels above threshold
        white_mask = (brightness > thresh).astype(np.uint8)   # 1 = white

        # Edge white: white pixels that border a non-white neighbor
        # Erosion shrinks the white region; what was removed = the edge
        kernel   = np.ones((3, 3), np.uint8)
        eroded   = cv2.erode(white_mask, kernel, iterations=1)
        edge_map = ((white_mask == 1) & (eroded == 0)).astype(np.uint8)  # (H, W)

        # Distance transform from edge pixels: dist[y,x] = distance to nearest edge
        # cv2.distanceTransform needs 0=foreground, so invert edge_map
        no_edge = (1 - edge_map).astype(np.uint8)
        dist    = cv2.distanceTransform(no_edge, cv2.DIST_L2, 5)  # (H, W) float32

        # Gradient darkening effect: intensity = add * max(0, 1 - dist/radius)
        effect = add * np.clip(1.0 - dist / radius, 0.0, 1.0)   # (H, W)
        effect_3 = effect[:, :, np.newaxis]   # (H, W, 1)

        # Where white AND edge-adjacent: darken composite
        # Where white AND NOT edge: nudge back toward white
        white_3 = white_mask[:, :, np.newaxis].astype(np.float32)  # (H, W, 1)

        self._composite = np.where(
            white_3 > 0,
            np.where(
                effect_3 > 0,
                # Edge zone: apply gradient darkening
                self._composite * (1.0 - effect_3),
                # Non-edge white: blend back toward white
                self._composite * (1.0 - sub) + sub
            ),
            self._composite   # non-white pixels: leave composite unchanged
        ).astype(np.float32)

        self._composite   = np.clip(self._composite, 0.0, 1.0)
        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        return self._composite.copy()


class MaxAccumulatorNode(BaseNode):
    """
    Max Brightness Accumulator
    --------------------------
    Accumulates the brightness of every incoming frame into a running sum,
    then normalizes the result using a soft dark-floor and gamma correction.

    HOW IT WORKS:
      Each frame contributes  srcBrightness * Add Factor  to every pixel bucket.
      When displayed, the bucket is normalized to 0-1.  Pixels that land in
      the bottom 10 % of the accumulated range are softly compressed (darkened)
      by the Sub Factor so they don't muddy the image.  Gamma is applied last
      to control the overall tonal curve.

    WORKFLOW:
      1. Connect an image source (Video Loader or Image Sequence) to the input.
      2. Click "Reset" to clear any previous result.
      3. Run a batch to feed frames through.
      4. Adjust Add Factor, Sub Factor, and Gamma while watching the output.

    PARAMETERS:
      Add Factor  — how much each frame contributes per pixel (lower = slower build).
      Sub Factor  — how much to suppress the darkest 10 % of accumulated values.
                    Higher = darker shadows, more contrast.
      Gamma       — tonal correction applied after normalization.
                    >1.0 darkens mid-tones; <1.0 brightens them.
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.add_id      = dpg.generate_uuid()
        self.sub_id      = dpg.generate_uuid()
        self.gamma_id    = dpg.generate_uuid()
        self.norm_id     = dpg.generate_uuid()
        self.reset_id    = dpg.generate_uuid()
        self.info_id     = dpg.generate_uuid()
        self.polarity_id = dpg.generate_uuid()
        self.decay_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Max Brightness Accumulator")
            dpg.add_separator()
            dpg.add_combo(
                ["Bright Pixels", "Dark Pixels"],
                label="Polarity", default_value="Bright Pixels",
                width=130, tag=self.polarity_id
            )
            dpg.add_text("  Dark = accumulates shadows/voids",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_slider_float(
                label="Add Factor",
                default_value=0.08,
                min_value=0.001, max_value=1.0,
                width=140, tag=self.add_id
            )
            dpg.add_slider_float(
                label="Decay per Frame",
                default_value=0.0,
                min_value=0.0, max_value=0.1,
                width=140, tag=self.decay_id
            )
            dpg.add_text("  subtracts flat amt each frame\n  creates threshold/equilibrium feel",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(
                label="Sub Factor",
                default_value=0.5,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.sub_id
            )
            dpg.add_slider_float(
                label="Gamma",
                default_value=1.5,
                min_value=0.1, max_value=5.0,
                width=140, tag=self.gamma_id
            )
            dpg.add_checkbox(label="Normalize (volatile)", tag=self.norm_id,
                             default_value=False)
            dpg.add_separator()
            dpg.add_button(label="Reset", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        self._accumulator  = None
        self._frame_count  = 0

    def reset(self, sender=None, data=None):
        """Clear the accumulation buffer."""
        self._accumulator = None
        self._frame_count = 0
        self._last_output = None
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return None   # cache in app.py handles non-advancing; this is a miss

        # Convert to grayscale brightness (0-1)
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2).astype(np.float32)
        else:
            gray = input_image.astype(np.float32)

        if self._accumulator is None or self._accumulator.shape != gray.shape:
            self._accumulator = np.zeros_like(gray)
            self._frame_count = 0

        add_factor = dpg.get_value(self.add_id)
        sub_factor = dpg.get_value(self.sub_id)
        gamma      = dpg.get_value(self.gamma_id)
        use_norm   = dpg.get_value(self.norm_id)
        polarity   = dpg.get_value(self.polarity_id)
        decay      = float(dpg.get_value(self.decay_id))

        # Polarity: bright mode accumulates luminosity; dark mode accumulates absence of it
        contribution = gray if polarity == "Bright Pixels" else (1.0 - gray)

        # Decay first: flat subtraction per frame creates threshold/equilibrium behavior.
        # Only pixels whose contribution exceeds the decay rate will net-positive accumulate.
        if decay > 0.0:
            self._accumulator = np.maximum(0.0, self._accumulator - decay)

        self._accumulator += contribution * add_factor
        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        if use_norm:
            # Legacy volatile mode: divide by current peak so latest frame
            # always fills the full 0-1 range (shifts older pixels down).
            acc_max = float(self._accumulator.max())
            if acc_max == 0:
                return np.zeros((*gray.shape, 3), dtype=np.float32)
            low_ceil = acc_max * 0.1
            low_mask = self._accumulator < low_ceil
            result = np.where(
                low_mask,
                (self._accumulator / (low_ceil + 1e-8)) * 0.5 * sub_factor,
                self._accumulator / acc_max
            ).astype(np.float32)
        else:
            # Stable clamp mode: values build gradually and stay where they land.
            # No dark-floor compression here — early frames produce small values
            # (~0.04) that would be crushed to near-zero by the floor, making the
            # first 10+ frames look black. Sub Factor is ignored in clamp mode.
            result = np.clip(self._accumulator, 0.0, 1.0).astype(np.float32)

        # Gamma correction: pow(val, 1/gamma)
        result = np.clip(result, 0.0, 1.0)
        result = np.power(result, 1.0 / max(gamma, 0.01))
        result = np.clip(result, 0.0, 1.0)

        return np.dstack((result, result, result)).astype(np.float32)


class FrameFilterNode(BaseNode):
    """
    Frame Filter
    ------------
    Removes frames that are too similar to the previous accepted frame.
    Useful for thinning out a sequence before feeding it into an accumulator,
    or for removing near-duplicate frames from a timelapse.

    HOW IT WORKS:
      The node keeps the last accepted frame as its internal reference.
      For each incoming frame it counts how many pixels have changed by
      more than the Pixel Threshold (in RGB distance).
      If the percentage of changed pixels is above the Change % threshold,
      the frame is accepted and passed downstream — and it becomes the new
      reference.  If the frame is too similar it is silently dropped
      (the node outputs None, which downstream nodes ignore).

    WORKFLOW:
      1. Connect an image sequence to the input.
      2. Connect the output to any accumulator or exporter.
      3. Run a batch.  Only significantly-different frames will pass through.
      4. Click "Reset Reference" to clear the stored reference frame.

    PARAMETERS:
      Change %        — minimum fraction of pixels that must change for a frame
                        to be accepted (0.0–1.0, default 0.15 = 15 %).
      Pixel Threshold — minimum RGB distance for a single pixel to count as
                        "changed" (0–441, default 80).
    """

    def build_ui(self):
        self.input_id       = dpg.generate_uuid()
        self.output_id      = dpg.generate_uuid()
        self.pct_id         = dpg.generate_uuid()
        self.px_thresh_id   = dpg.generate_uuid()
        self.reset_id       = dpg.generate_uuid()
        self.info_id        = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Frame Filter")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Change %",
                default_value=0.15,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.pct_id
            )
            dpg.add_slider_float(
                label="Pixel Threshold",
                default_value=80.0,
                min_value=0.0, max_value=441.0,
                width=140, tag=self.px_thresh_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset Reference", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Waiting for first frame", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Filtered Out")

        self._reference  = None   # last accepted frame
        self._in_count   = 0
        self._out_count  = 0

    def reset(self, sender=None, data=None):
        """Clear the stored reference frame."""
        self._reference   = None
        self._in_count    = 0
        self._out_count   = 0
        self._last_output = None
        dpg.set_value(self.info_id, "Waiting for first frame")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        self._in_count += 1

        # First frame always passes and becomes the reference
        if self._reference is None or self._reference.shape != img.shape:
            self._reference = img.copy()
            self._out_count += 1
            dpg.set_value(self.info_id, f"In:{self._in_count}  Out:{self._out_count}")
            return img

        pct_threshold = dpg.get_value(self.pct_id)
        px_threshold  = dpg.get_value(self.px_thresh_id) / 255.0  # normalise to 0-1 scale

        # Euclidean RGB distance per pixel
        diff = img[:, :, :3] - self._reference[:, :, :3]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))

        changed_fraction = float(np.mean(dist > px_threshold))

        if changed_fraction >= pct_threshold:
            # Accept: update reference and pass frame downstream
            self._reference = img.copy()
            self._out_count += 1
            dpg.set_value(self.info_id, f"In:{self._in_count}  Out:{self._out_count}")
            return img
        else:
            # Reject: return None so downstream nodes skip this frame
            dpg.set_value(self.info_id, f"In:{self._in_count}  Out:{self._out_count} (skipped)")
            return None


class BrightnessAccumulatorNode(BaseNode):
    """
    Brightness Stacker
    ------------------
    Builds a soft temporal composite by accumulating pixel brightness across
    frames. Areas that are consistently bright across the batch stay bright;
    areas that are sporadically dark fade. Feels like a long-exposure blend
    or a slow temporal collection — not a hard max or min.

    HOW IT WORKS:
      Each frame is weighted by its position in the batch:
        weight = (1 - t) * t^PF   where t = frame / total
      The weight peaks late in the batch (at t = PF/(PF+1)).

      Contribution is PROPORTIONAL to how far above Threshold a pixel is —
      not binary. A pixel exactly at threshold contributes 0; a fully-bright
      pixel contributes the full frame weight. Subtle gradients stay subtle.

      Below-threshold pixels are gently decayed by Dark Dampen each frame.

      Output is normalised by the cumulative weight seen so far, so the
      scale is stable across the entire batch — no jump or flip per frame.

    WORKFLOW:
      1. Connect an image sequence to the input.
      2. Set Total Frames to match the number of frames in your batch.
      3. Click Reset, then run the batch.
      4. Tweak Power Factor — higher = weight concentrated toward later frames.
         Try 1.0–3.0 for more even contribution across all frames.

    PARAMETERS:
      Total Frames      — expected frame count (sets the weight curve shape).
      Power Factor      — where in the batch the weight peaks. 1.0 = even-ish.
      Brightness Thresh — pixels below this fade out; above this accumulate.
                          Set near 0 for maximum sensitivity / temporal blur feel.
      Dark Dampen       — how fast below-threshold pixels pull toward black.
                          Near 0 = very slow fade, good for ghost/trail effects.
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.total_id    = dpg.generate_uuid()
        self.pf_id       = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.dampen_id   = dpg.generate_uuid()
        self.reset_id    = dpg.generate_uuid()
        self.info_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        self.dyn_id = dpg.generate_uuid()

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Brightness Stacker")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Brightness Thresh",
                default_value=0.235,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_float(
                label="Dark Dampen",
                default_value=0.009,
                min_value=0.0, max_value=0.1,
                width=140, tag=self.dampen_id
            )
            dpg.add_separator()
            dpg.add_checkbox(label="Dynamic Weight", default_value=False, tag=self.dyn_id)
            dpg.add_text("  ^ uses power-factor curve", color=[120,120,120,200])
            dpg.add_slider_int(
                label="Total Frames",
                default_value=100,
                min_value=1, max_value=5000,
                width=140, tag=self.total_id
            )
            dpg.add_slider_float(
                label="Power Factor",
                default_value=7.0,
                min_value=0.1, max_value=20.0,
                width=140, tag=self.pf_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        self._accumulator  = None
        self._frame_count  = 0
        self._total_weight = 0.0   # running sum of frame weights for stable normalisation

    def reset(self, sender=None, data=None):
        self._accumulator  = None
        self._frame_count  = 0
        self._total_weight = 0.0
        self._last_output  = None
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return None   # cache in app.py handles non-advancing; this is a miss

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        if self._accumulator is None or self._accumulator.shape[:2] != (h, w):
            self._accumulator  = np.zeros((h, w, 3), dtype=np.float32)
            self._frame_count  = 0
            self._total_weight = 0.0

        total    = max(dpg.get_value(self.total_id), 1)
        pf       = float(dpg.get_value(self.pf_id))
        thresh   = float(dpg.get_value(self.thresh_id))
        dampen   = float(dpg.get_value(self.dampen_id))
        use_dyn  = dpg.get_value(self.dyn_id)

        if use_dyn:
            # Power-factor curve — peaks late in the batch, near-zero at start/end.
            # Clamp t to [0,1] so weight never goes negative past Total Frames.
            t      = min(float(self._frame_count) / total, 1.0)
            weight = (1.0 - t) * (t ** pf)
        else:
            # Even weight — every frame contributes equally, no buckets.
            weight = 1.0

        self._total_weight += weight

        # Per-pixel brightness
        brightness = np.mean(img[:, :, :3], axis=2, keepdims=True)  # (H,W,1)

        # Contribution is PROPORTIONAL to brightness above threshold — not binary.
        # A pixel at threshold contributes 0; a fully-bright pixel contributes 1.
        denom  = max(1.0 - thresh, 0.01)
        contrib = np.clip((brightness - thresh) / denom, 0.0, 1.0)  # (H,W,1)

        # Below-threshold pixels: decay existing accumulation (dark dampen)
        # Above-threshold pixels: no decay, only addition
        decay = np.where(brightness < thresh, 1.0 - dampen, 1.0)

        self._accumulator = (
            self._accumulator * decay + contrib * weight
        ).astype(np.float32)

        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        # Normalise output.
        # Static mode: divide by Total Frames (fixed denominator) so the output
        # stays stable as the loop repeats — dividing by ever-growing _total_weight
        # would send the output toward black on long loops.
        # Dynamic mode: _total_weight converges naturally (weights → 0 after total
        # frames), so it is safe to use as denominator.
        if self._total_weight > 0:
            if use_dyn:
                out = np.clip(self._accumulator / self._total_weight, 0.0, 1.0)
            else:
                out = np.clip(self._accumulator / max(total, 1), 0.0, 1.0)
        else:
            out = np.zeros_like(self._accumulator)

        return out.astype(np.float32)


class SequentialStitchNode(BaseNode):
    """
    Sequential Stitch
    -----------------
    Builds a composite image by extracting a horizontal strip from each
    incoming frame and stacking the strips vertically.  The bottom edge of
    each strip is alpha-faded so adjacent strips blend smoothly together.

    HOW IT WORKS:
      For each incoming frame:
        1. A strip of Section Height pixels is sampled from Sample Y down.
        2. The bottom Overlap pixels of that strip are faded to transparent.
        3. The strip is blended into the output canvas at the current stitch
           position, then the position advances by (Section Height - Overlap).
      When the canvas is full, no more strips are added until Reset.

    WORKFLOW:
      1. Connect an image sequence to the input.
      2. Set Canvas Height to your desired output size.
      3. Click Reset and run a batch.
      4. Connect to a Viewer to watch the composite build.

    PARAMETERS:
      Sample Y       — vertical offset within each source frame to start sampling.
      Section Height — height (px) of each strip extracted from the source.
      Overlap        — height (px) of the alpha-fade zone at the bottom of each strip.
      Canvas Height  — total height of the output composite in pixels.
    """

    def build_ui(self):
        self.input_id        = dpg.generate_uuid()
        self.output_id       = dpg.generate_uuid()
        self.sample_y_id     = dpg.generate_uuid()
        self.section_id      = dpg.generate_uuid()
        self.overlap_id      = dpg.generate_uuid()
        self.canvas_h_id     = dpg.generate_uuid()
        self.step_toggle_id  = dpg.generate_uuid()
        self.step_size_id    = dpg.generate_uuid()
        self.step_dir_id     = dpg.generate_uuid()
        self.reset_id        = dpg.generate_uuid()
        self.info_id         = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Sequential Stitch")
            dpg.add_separator()
            dpg.add_slider_int(
                label="Sample Y",
                default_value=1055,
                min_value=0, max_value=4000,
                width=140, tag=self.sample_y_id
            )
            dpg.add_slider_int(
                label="Section Height",
                default_value=25,
                min_value=1, max_value=500,
                width=140, tag=self.section_id,
                callback=self._on_section_height_changed
            )
            dpg.add_slider_int(
                label="Overlap",
                default_value=12,
                min_value=0, max_value=200,
                width=140, tag=self.overlap_id
            )
            dpg.add_slider_int(
                label="Canvas Height",
                default_value=1080,
                min_value=100, max_value=8000,
                width=140, tag=self.canvas_h_id
            )
            dpg.add_separator()
            dpg.add_checkbox(
                label="Sample Step",
                default_value=False,
                tag=self.step_toggle_id
            )
            dpg.add_slider_int(
                label="Step Size (px)",
                default_value=5,
                min_value=1, max_value=200,
                width=140, tag=self.step_size_id
            )
            dpg.add_combo(
                label="Direction",
                items=["Down", "Up"],
                default_value="Down",
                width=100, tag=self.step_dir_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset Canvas", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Strips: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        self._canvas         = None   # float32 RGB, (canvas_h, img_w, 3)
        self._draw_y         = 0      # current paste position in canvas
        self._strip_count    = 0
        self._last_sec_h     = None   # detect parameter changes → auto-reset
        self._last_img_h     = 1080   # last known source image height
        self._current_sample = None   # live Y position when Sample Step is on

    def _on_section_height_changed(self, sender=None, val=None):
        """When Section Height changes, anchor Sample Y so the strip stays near the bottom."""
        if val is None:
            val = dpg.get_value(self.section_id)
        # Keep bottom of strip at bottom of image: sample_y = img_h - sec_h
        new_y = max(0, self._last_img_h - val)
        dpg.set_value(self.sample_y_id, new_y)

    def reset(self, sender=None, data=None):
        self._canvas         = None
        self._draw_y         = 0
        self._strip_count    = 0
        self._last_sec_h     = None
        self._current_sample = None
        self._last_output    = None
        dpg.set_value(self.info_id, "Strips: 0")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h_src, w_src = img.shape[:2]

        # Update known image height (used by the Section Height callback for auto-Y)
        self._last_img_h = h_src

        canvas_h   = dpg.get_value(self.canvas_h_id)
        sec_h      = max(dpg.get_value(self.section_id), 1)
        overlap    = min(dpg.get_value(self.overlap_id), sec_h - 1)
        use_step   = dpg.get_value(self.step_toggle_id)
        step_size  = dpg.get_value(self.step_size_id)
        step_dir   = dpg.get_value(self.step_dir_id)   # "Down" or "Up"

        # Initialise canvas on first frame, if dimensions changed, or if
        # Section Height changed (parameter change = intent to start fresh)
        if self._canvas is None or self._canvas.shape[1] != w_src or self._canvas.shape[0] != canvas_h or self._last_sec_h != sec_h:
            self._canvas         = np.zeros((canvas_h, w_src, 3), dtype=np.float32)
            self._draw_y         = 0
            self._strip_count    = 0
            self._last_sec_h     = sec_h
            self._current_sample = None   # reset scroll position too

        # Canvas full — just output what we have
        if self._draw_y >= canvas_h:
            return self._canvas.copy()

        # Determine which Y to sample from this frame
        if use_step:
            # On the very first strip (or after reset) seed from the slider value
            if self._current_sample is None:
                self._current_sample = float(dpg.get_value(self.sample_y_id))
            sample_y = int(round(self._current_sample))
            # Advance the scroll position for NEXT frame
            if step_dir == "Down":
                self._current_sample = min(
                    self._current_sample + step_size,
                    h_src - sec_h
                )
            else:  # Up
                self._current_sample = max(
                    self._current_sample - step_size,
                    0.0
                )
        else:
            # Static mode — always use the slider value directly
            self._current_sample = None
            sample_y = dpg.get_value(self.sample_y_id)

        # Clamp sample window to source image bounds
        y0 = min(sample_y, max(0, h_src - sec_h))
        y1 = min(y0 + sec_h, h_src)
        strip = img[y0:y1, :, :3].copy()   # actual strip (may be shorter than sec_h)
        actual_h = strip.shape[0]
        if actual_h == 0:
            return self._canvas.copy()

        # Fade IN at the top of each strip (0 → 1 over first `overlap` rows).
        # This blends the new strip smoothly over the solid bottom of the
        # previous strip — the cross-fade happens at the seam, not below it.
        alpha = np.ones(actual_h, dtype=np.float32)
        if overlap > 0:
            fade_len = min(overlap, actual_h)
            alpha[:fade_len] = np.linspace(0.0, 1.0, fade_len)
        alpha = alpha[:, np.newaxis, np.newaxis]  # (H, 1, 1) for broadcasting

        # Paste into canvas with alpha blending
        paste_end = min(self._draw_y + actual_h, canvas_h)
        paste_h   = paste_end - self._draw_y
        strip_crop = strip[:paste_h]
        alpha_crop = alpha[:paste_h]

        self._canvas[self._draw_y:paste_end] = (
            self._canvas[self._draw_y:paste_end] * (1.0 - alpha_crop)
            + strip_crop * alpha_crop
        )

        # Advance stitch position (overlap creates cross-fade with next strip)
        self._draw_y  += max(1, actual_h - overlap)
        self._strip_count += 1
        dpg.set_value(self.info_id, f"Strips: {self._strip_count}  Y: {self._draw_y}/{canvas_h}")

        return self._canvas.copy()


class ColorMaskNode(BaseNode):
    """
    Color Mask
    ----------
    Creates a mask from an image based on colour similarity.
    Pixels matching the Target Color become white; everything else black.

    THE BLUE-SKY PROBLEM — why two tolerances:
      A single threshold is a sphere in colour space — widening it to catch
      dark AND light greens also catches blues, because blue and green are
      adjacent spectrally.  The solution is two separate tolerances:

        Hue / Colour Range  — how far the colour itself can shift.
                              Keep this TIGHT.  Green stays green.
        Brightness Range    — how much lighter/darker is allowed.
                              Make this WIDE.  Dark green → light green.

      In HSV: Hue Range = H axis only.  Brightness Range = V axis only.
      In LAB: Colour Range = A+B chroma axes.  Brightness Range = L axis.
      In RGB: single Threshold (no clean axis separation in raw RGB).

    THREE COLOR SPACES:
      RGB  — simple Euclidean distance.  Single Threshold slider.
      HSV  — hue/saturation/value.  Best for colour-under-changing-light.
      LAB  — perceptual (how your eye judges similarity).  Most natural.

    SOFT MASK:
      Gradient output instead of hard cut.  Pixels near the edge get partial
      values — no jagged outlines, blends naturally downstream.

    SAMPLE FROM IMAGE:
      Enter X / Y coordinates and click "Sample Pixel" to pull the colour
      from the live image into the Target Color swatch.
    """

    def build_ui(self):
        self.input_id      = dpg.generate_uuid()
        self.output_id     = dpg.generate_uuid()
        self.color_id      = dpg.generate_uuid()
        self.space_id      = dpg.generate_uuid()
        self.hue_range_id  = dpg.generate_uuid()
        self.brt_range_id  = dpg.generate_uuid()
        self.threshold_id  = dpg.generate_uuid()
        self.falloff_id    = dpg.generate_uuid()
        self.bell_width_id = dpg.generate_uuid()
        self.invert_id     = dpg.generate_uuid()
        self.sample_x_id   = dpg.generate_uuid()
        self.sample_y_id   = dpg.generate_uuid()
        self.patch_id      = dpg.generate_uuid()
        self._loupe_tex_id = dpg.generate_uuid()
        self._loupe_win_id = dpg.generate_uuid()
        self._loupe_x_id   = dpg.generate_uuid()
        self._loupe_y_id   = dpg.generate_uuid()
        self._loupe_zoom_id= dpg.generate_uuid()
        self._loupe_info_id= dpg.generate_uuid()
        self._loupe_swatch = dpg.generate_uuid()
        self._loupe_size   = 300   # display pixels

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Mask")
            dpg.add_separator()

            dpg.add_color_edit(
                label="Target Color",
                default_value=[255, 0, 0, 255],
                tag=self.color_id,
                no_alpha=True,
                width=140
            )
            dpg.add_combo(
                ["RGB", "HSV", "LAB"],
                default_value="HSV",
                label="Color Space",
                width=80,
                tag=self.space_id
            )
            dpg.add_separator()
            dpg.add_slider_float(
                label="Hue / Colour Range",
                default_value=15.0,
                min_value=0.0, max_value=100.0,
                width=140, tag=self.hue_range_id
            )
            dpg.add_text("  ^ colour axis — keep tight", color=[120, 120, 120, 200])
            dpg.add_slider_float(
                label="Brightness Range",
                default_value=60.0,
                min_value=0.0, max_value=100.0,
                width=140, tag=self.brt_range_id
            )
            dpg.add_text("  ^ dark-to-light — can be wide", color=[120, 120, 120, 200])
            dpg.add_slider_float(
                label="RGB Threshold",
                default_value=90.0,
                min_value=0.0, max_value=441.0,
                width=140, tag=self.threshold_id
            )
            dpg.add_text("  ^ used only in RGB mode", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_combo(
                ["Hard", "Linear", "Bell"],
                default_value="Bell",
                label="Falloff",
                width=80,
                tag=self.falloff_id
            )
            dpg.add_text("  ^ Bell = Gaussian curve, no hard edge", color=[120, 120, 120, 200])
            dpg.add_slider_float(
                label="Bell Width",
                default_value=1.5,
                min_value=0.1, max_value=5.0,
                width=140, tag=self.bell_width_id
            )
            dpg.add_text("  ^ narrow=sharp peak, wide=gentle fade", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_checkbox(label="Invert (match=black)", default_value=False, tag=self.invert_id)
            dpg.add_separator()
            dpg.add_text("Sample colour from image:", color=[160, 160, 160, 200])
            dpg.add_drag_int(label="X", default_value=0, min_value=0, max_value=9999,
                             width=80, tag=self.sample_x_id)
            dpg.add_drag_int(label="Y", default_value=0, min_value=0, max_value=9999,
                             width=80, tag=self.sample_y_id)
            dpg.add_button(label="Sample Pixel", callback=self._sample_pixel)
            dpg.add_separator()
            dpg.add_slider_int(label="Patch Radius", default_value=20,
                               min_value=1, max_value=100,
                               width=100, tag=self.patch_id)
            dpg.add_button(label="Find Darkest Nearby", callback=self._find_darkest)
            dpg.add_text("  ^ darkest matching hue near X/Y", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_button(label="Open Colour Loupe…", callback=self._open_loupe)
            dpg.add_text("  ^ popup magnifier — navigate & pick", color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Mask Out")

        self._current_image = None

    # ------------------------------------------------------------------

    def _set_color_from_rgb(self, r, g, b):
        dpg.set_value(self.color_id, [int(r * 255), int(g * 255), int(b * 255), 255])

    def _sample_pixel(self, s=None, d=None):
        if self._current_image is None:
            return
        img = np.clip(self._current_image, 0.0, 1.0)
        h, w = img.shape[:2]
        x = min(max(0, dpg.get_value(self.sample_x_id)), w - 1)
        y = min(max(0, dpg.get_value(self.sample_y_id)), h - 1)
        r, g, b = (img[y, x, 0], img[y, x, 1], img[y, x, 2]) if img.ndim == 3 \
                  else (img[y, x],) * 3
        self._set_color_from_rgb(r, g, b)

    # ------------------------------------------------------------------
    # Colour Loupe popup
    # ------------------------------------------------------------------

    def _open_loupe(self, s=None, d=None):
        if self._current_image is None:
            return

        ls = self._loupe_size
        win = self._loupe_win_id

        # Close and recreate if already open (cleans up stale state)
        if dpg.does_item_exist(win):
            dpg.delete_item(win)

        # Register the loupe texture if not done yet
        if not dpg.does_item_exist(self._loupe_tex_id):
            blank = np.zeros(ls * ls * 4, dtype=np.float32)
            dpg.add_dynamic_texture(ls, ls, blank,
                                    tag=self._loupe_tex_id,
                                    parent="texture_registry")

        h, w = self._current_image.shape[:2]
        cx = dpg.get_value(self.sample_x_id)
        cy = dpg.get_value(self.sample_y_id)

        with dpg.window(label="Colour Loupe", tag=win,
                        width=ls + 40, height=ls + 220, pos=[300, 150]):
            dpg.add_text("Move sliders to navigate — centre pixel is sampled")
            dpg.add_image(self._loupe_tex_id, width=ls, height=ls)
            dpg.add_text("", tag=self._loupe_info_id, color=[180, 220, 180, 200])
            dpg.add_color_edit(label="Centre colour", tag=self._loupe_swatch,
                               default_value=[255, 0, 0, 255],
                               no_alpha=True, no_inputs=True, width=ls)
            dpg.add_separator()
            dpg.add_slider_int(label="X", default_value=cx,
                               min_value=0, max_value=w - 1,
                               width=ls, tag=self._loupe_x_id,
                               callback=self._update_loupe)
            dpg.add_slider_int(label="Y", default_value=cy,
                               min_value=0, max_value=h - 1,
                               width=ls, tag=self._loupe_y_id,
                               callback=self._update_loupe)
            dpg.add_slider_int(label="View size (px)", default_value=60,
                               min_value=10, max_value=300,
                               width=ls, tag=self._loupe_zoom_id,
                               callback=self._update_loupe)
            dpg.add_separator()
            dpg.add_button(label="Sample Centre Pixel",
                           callback=self._loupe_sample_center)
            dpg.add_button(label="Find Darkest in View",
                           callback=self._loupe_find_darkest)

        self._update_loupe()

    def _update_loupe(self, s=None, d=None):
        if self._current_image is None:
            return
        if not dpg.does_item_exist(self._loupe_tex_id):
            return

        ls   = self._loupe_size
        img  = np.clip(self._current_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]
        cx   = int(np.clip(dpg.get_value(self._loupe_x_id), 0, w - 1))
        cy   = int(np.clip(dpg.get_value(self._loupe_y_id), 0, h - 1))
        half = max(5, dpg.get_value(self._loupe_zoom_id) // 2)

        x0, x1 = max(0, cx - half), min(w, cx + half + 1)
        y0, y1 = max(0, cy - half), min(h, cy + half + 1)
        crop   = img[y0:y1, x0:x1]

        if crop.size == 0:
            return

        # Zoom crop to fill the loupe display
        zoomed = cv2.resize(crop, (ls, ls), interpolation=cv2.INTER_NEAREST)

        # Draw a small crosshair at the centre
        mid = ls // 2
        zoomed[mid - 1:mid + 2, :] = np.array([1.0, 0.0, 0.0])
        zoomed[:, mid - 1:mid + 2] = np.array([1.0, 0.0, 0.0])

        if zoomed.ndim == 2:
            zoomed = np.dstack([zoomed] * 3)
        alpha  = np.ones((*zoomed.shape[:2], 1), dtype=np.float32)
        rgba   = np.concatenate([zoomed[:, :, :3], alpha], axis=2)
        dpg.set_value(self._loupe_tex_id, rgba.ravel())

        # Centre pixel colour for the swatch
        c_img = img[cy, cx] if img.ndim == 3 else np.array([img[cy, cx]] * 3)
        r, g, b = float(c_img[0]), float(c_img[1]), float(c_img[2])
        dpg.set_value(self._loupe_swatch,
                      [int(r * 255), int(g * 255), int(b * 255), 255])
        dpg.set_value(self._loupe_info_id,
                      f"Centre ({cx},{cy})  RGB {int(r*255)} {int(g*255)} {int(b*255)}")

    def _loupe_sample_center(self, s=None, d=None):
        if self._current_image is None:
            return
        img = np.clip(self._current_image, 0.0, 1.0)
        h, w = img.shape[:2]
        cx = int(np.clip(dpg.get_value(self._loupe_x_id), 0, w - 1))
        cy = int(np.clip(dpg.get_value(self._loupe_y_id), 0, h - 1))
        r, g, b = (img[cy, cx, 0], img[cy, cx, 1], img[cy, cx, 2]) \
                  if img.ndim == 3 else (img[cy, cx],) * 3
        self._set_color_from_rgb(r, g, b)
        # Sync back to node's sample coords
        dpg.set_value(self.sample_x_id, cx)
        dpg.set_value(self.sample_y_id, cy)

    def _loupe_find_darkest(self, s=None, d=None):
        """Find darkest hue-matching pixel within the current loupe view."""
        if self._current_image is None:
            return
        img = np.clip(self._current_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]
        cx   = int(np.clip(dpg.get_value(self._loupe_x_id), 0, w - 1))
        cy   = int(np.clip(dpg.get_value(self._loupe_y_id), 0, h - 1))
        half = max(5, dpg.get_value(self._loupe_zoom_id) // 2)

        x0, x1 = max(0, cx - half), min(w, cx + half + 1)
        y0, y1 = max(0, cy - half), min(h, cy + half + 1)
        patch   = img[y0:y1, x0:x1, :3] if img.ndim == 3 else \
                  np.dstack([img[y0:y1, x0:x1]] * 3)

        patch_u8 = (patch * 255).astype(np.uint8)
        hsv      = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

        rgba    = dpg.get_value(self.color_id)
        tr, tg, tb = rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0
        tgt_u8  = np.array([[[tr*255, tg*255, tb*255]]], dtype=np.uint8)
        tgt_hsv = cv2.cvtColor(tgt_u8, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)
        th      = tgt_hsv[0] / 180.0 * 100.0

        h_norm  = hsv[:, :, 0] / 180.0 * 100.0
        dh      = np.abs(h_norm - th)
        dh      = np.minimum(dh, 100.0 - dh)

        hue_match = dh < 30.0
        if not hue_match.any():
            hue_match = np.ones_like(dh, dtype=bool)

        v_map = hsv[:, :, 2].copy()
        v_map[~hue_match] = 999.0
        flat_idx = np.argmin(v_map)
        py_l, px_l = np.unravel_index(flat_idx, v_map.shape)

        best_r = patch[py_l, px_l, 0]
        best_g = patch[py_l, px_l, 1]
        best_b = patch[py_l, px_l, 2]
        self._set_color_from_rgb(best_r, best_g, best_b)

        new_cx, new_cy = int(x0 + px_l), int(y0 + py_l)
        dpg.set_value(self._loupe_x_id,  new_cx)
        dpg.set_value(self._loupe_y_id,  new_cy)
        dpg.set_value(self.sample_x_id,  new_cx)
        dpg.set_value(self.sample_y_id,  new_cy)
        self._update_loupe()

    def _find_darkest(self, s=None, d=None):
        """In a patch around Sample X/Y, find the darkest pixel that roughly
        matches the current target hue, then set that as the new target colour.
        This is the 'select darkest of the group' workflow — pair it with a wide
        Brightness Range and Bell falloff to capture all lighter variants."""
        if self._current_image is None:
            return
        img = np.clip(self._current_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]
        cx = min(max(0, dpg.get_value(self.sample_x_id)), w - 1)
        cy = min(max(0, dpg.get_value(self.sample_y_id)), h - 1)
        r  = dpg.get_value(self.patch_id)

        # Crop the patch
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        patch   = img[y0:y1, x0:x1, :3] if img.ndim == 3 else \
                  np.dstack([img[y0:y1, x0:x1]] * 3)

        # Convert patch to HSV
        patch_u8 = (patch * 255).astype(np.uint8)
        hsv      = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

        # Current target hue (for filtering)
        rgba    = dpg.get_value(self.color_id)
        tr, tg, tb = rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0
        tgt_u8  = np.array([[[tr * 255, tg * 255, tb * 255]]], dtype=np.uint8)
        tgt_hsv = cv2.cvtColor(tgt_u8, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)
        th      = tgt_hsv[0] / 180.0 * 100.0

        h_norm  = hsv[:, :, 0] / 180.0 * 100.0
        dh      = np.abs(h_norm - th)
        dh      = np.minimum(dh, 100.0 - dh)

        # Find pixels with roughly matching hue (within 30 units)
        hue_match = dh < 30.0
        if not hue_match.any():
            hue_match = np.ones_like(dh, dtype=bool)   # fallback: use whole patch

        # Among matching pixels, pick the one with lowest Value (darkest)
        v_map = hsv[:, :, 2].copy()
        v_map[~hue_match] = 999.0
        flat_idx = np.argmin(v_map)
        py_local, px_local = np.unravel_index(flat_idx, v_map.shape)

        best_r = patch[py_local, px_local, 0]
        best_g = patch[py_local, px_local, 1]
        best_b = patch[py_local, px_local, 2]
        self._set_color_from_rgb(best_r, best_g, best_b)
        dpg.set_value(self.sample_x_id, int(x0 + px_local))
        dpg.set_value(self.sample_y_id, int(y0 + py_local))

    @staticmethod
    def _apply_falloff(dist, range_val, mode, bell_width):
        """Convert a distance map to a 0-1 mask using the chosen falloff curve."""
        r = max(range_val, 1e-6)
        if mode == "Hard":
            return np.where(dist <= r, 1.0, 0.0).astype(np.float32)
        elif mode == "Linear":
            return np.clip(1.0 - dist / r, 0.0, 1.0).astype(np.float32)
        else:  # Bell — Gaussian: exp(-0.5 * (dist / sigma)^2)
            # sigma = range / bell_width so narrower bell_width = steeper falloff
            sigma = r / max(bell_width, 0.01)
            return np.exp(-0.5 * (dist / sigma) ** 2).astype(np.float32)

    def process(self, input_image):
        if input_image is None:
            return None

        self._current_image = input_image
        img_f = np.clip(input_image, 0.0, 1.0).astype(np.float32)

        rgba       = dpg.get_value(self.color_id)
        space      = dpg.get_value(self.space_id)
        hue_range  = dpg.get_value(self.hue_range_id)
        brt_range  = dpg.get_value(self.brt_range_id)
        threshold  = dpg.get_value(self.threshold_id)
        falloff    = dpg.get_value(self.falloff_id)
        bell_w     = dpg.get_value(self.bell_width_id)
        invert     = dpg.get_value(self.invert_id)

        tr, tg, tb = rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0
        F = self._apply_falloff

        if space == "RGB":
            img255 = img_f[:, :, :3] * 255.0
            tgt    = np.array([tr * 255, tg * 255, tb * 255], dtype=np.float32)
            dist   = np.sqrt(np.sum((img255 - tgt) ** 2, axis=2))
            mask   = F(dist, threshold, falloff, bell_w)

        elif space == "HSV":
            img_u8  = (img_f[:, :, :3] * 255).astype(np.uint8)
            hsv     = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
            h_norm  = hsv[:, :, 0] / 180.0 * 100.0
            s_norm  = hsv[:, :, 1] / 255.0 * 100.0
            v_norm  = hsv[:, :, 2] / 255.0 * 100.0

            tgt_u8  = np.array([[[tr * 255, tg * 255, tb * 255]]], dtype=np.uint8)
            tgt_hsv = cv2.cvtColor(tgt_u8, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)
            th      = tgt_hsv[0] / 180.0 * 100.0
            tv      = tgt_hsv[2] / 255.0 * 100.0

            dh = np.abs(h_norm - th)
            dh = np.minimum(dh, 100.0 - dh)   # circular hue
            ds = np.abs(s_norm - (tgt_hsv[1] / 255.0 * 100.0))
            dv = np.abs(v_norm - tv)

            colour_dist = np.sqrt(dh ** 2 + ds ** 2)
            # Independent bell/falloff on colour axis and brightness axis
            hue_factor = F(colour_dist, hue_range, falloff, bell_w)
            brt_factor = F(dv,          brt_range, falloff, bell_w)
            mask = hue_factor * brt_factor

        else:  # LAB
            img_u8  = (img_f[:, :, :3] * 255).astype(np.uint8)
            lab     = cv2.cvtColor(img_u8, cv2.COLOR_RGB2Lab).astype(np.float32)
            tgt_u8  = np.array([[[tr * 255, tg * 255, tb * 255]]], dtype=np.uint8)
            tgt_lab = cv2.cvtColor(tgt_u8, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)

            dl          = np.abs(lab[:, :, 0] - tgt_lab[0])
            colour_dist = np.sqrt((lab[:, :, 1] - tgt_lab[1]) ** 2 +
                                  (lab[:, :, 2] - tgt_lab[2]) ** 2)

            hue_t = hue_range * 1.28
            hue_factor = F(colour_dist, hue_t,     falloff, bell_w)
            brt_factor = F(dl,          brt_range,  falloff, bell_w)
            mask = hue_factor * brt_factor

        if invert:
            mask = 1.0 - mask

        return np.dstack((mask, mask, mask)).astype(np.float32)


class SnapshotContactSheetNode(BaseNode):
    """
    Snapshot Contact Sheet
    ----------------------
    Records before/after image pairs along with the current pipeline
    settings, then exports them as a single reference PNG contact sheet.

    Each saved snapshot becomes one row in the sheet (oldest at top),
    showing the Before image, the After image, and a list of every node
    in the workspace with its current parameter values.

    HOW TO USE:
      1. Connect your SOURCE image (before any processing) to "Before".
      2. Connect your PROCESSED image to "After".
      3. Dial in the settings you want to record.
      4. Click "Add Snapshot" — the current pair is captured.
      5. Repeat steps 3-4 as many times as you like.
      6. Click "Save Contact Sheet" to export a PNG to
         output_data/snapshots/.
      7. Click "Clear All" to start a fresh sheet.

    OUTPUTS:
      The "After (Pass-through)" pin re-emits the After image so you can
      keep chaining nodes downstream without interrupting the pipeline.
    """

    # Layout constants (pixels)
    THUMB_W  = 240
    THUMB_H  = 160
    TEXT_W   = 340
    PAD      = 12
    FONT_SZ  = 11
    LINE_H   = 15   # vertical spacing per text line

    def build_ui(self):
        # --- Pin IDs ---
        self.input_before_id = dpg.generate_uuid()
        self.input_after_id  = dpg.generate_uuid()
        self.output_id       = dpg.generate_uuid()

        # --- Widget IDs ---
        self.snap_btn_id  = dpg.generate_uuid()
        self.save_btn_id  = dpg.generate_uuid()
        self.clear_btn_id = dpg.generate_uuid()
        self.count_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_before_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Before (Source)")

        with dpg.node_attribute(tag=self.input_after_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("After (Processed)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Contact Sheet Recorder")
            dpg.add_separator()
            dpg.add_button(label="Add Snapshot",      tag=self.snap_btn_id,  callback=self._add_snapshot)
            dpg.add_button(label="Save Contact Sheet", tag=self.save_btn_id,  callback=self._save_sheet)
            dpg.add_button(label="Clear All",          tag=self.clear_btn_id, callback=self._clear)
            dpg.add_text("Snapshots: 0", tag=self.count_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("After (Pass-through)")

        # Internal state
        self._current_before = None
        self._current_after  = None
        self._snapshots      = []   # list of dicts: index, before, after, settings

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def process(self, before_img, after_img):
        """
        Receives the Before and After images each pipeline tick.
        Stores them for use when the user clicks Add Snapshot.
        Passes the After image through so downstream nodes still work.
        """
        self._current_before = before_img
        self._current_after  = after_img
        return after_img

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------

    def _add_snapshot(self, sender=None, data=None):
        """Capture the current before/after pair and all node settings."""
        if self._current_after is None:
            dpg.set_value(self.count_id, "No image yet — connect nodes first")
            return

        before = (self._current_before.copy()
                  if self._current_before is not None
                  else np.zeros_like(self._current_after))

        self._snapshots.append({
            "index":    len(self._snapshots) + 1,
            "before":   before,
            "after":    self._current_after.copy(),
            "settings": self._read_all_node_settings(),
        })
        dpg.set_value(self.count_id, f"Snapshots: {len(self._snapshots)}")

    def _clear(self, sender=None, data=None):
        """Discard all stored snapshots."""
        self._snapshots      = []
        self._current_before = None
        self._current_after  = None
        dpg.set_value(self.count_id, "Snapshots: 0")

    def _save_sheet(self, sender=None, data=None):
        """Render and save the contact sheet PNG."""
        if not self._snapshots:
            dpg.set_value(self.count_id, "Nothing to save yet")
            return
        try:
            from PIL import Image, ImageDraw, ImageFont
            self._render_pil()
        except ImportError:
            self._render_cv2()

    # ------------------------------------------------------------------
    # Settings reader — walks the entire node editor
    # ------------------------------------------------------------------

    def _read_all_node_settings(self):
        """
        Returns a list of (node_label, {param: value}) for every node
        in the editor, skipping this node itself and entries with no
        readable parameters.
        """
        result = []
        try:
            node_ids = dpg.get_item_children("main_editor", slot=1)
        except Exception:
            return result

        for nid in node_ids:
            if nid == self.node_id:
                continue  # skip self
            label  = dpg.get_item_label(nid) or "Node"
            values = {}
            self._scan_values(nid, values)
            if values:
                result.append((label, values))
        return result

    def _scan_values(self, item_id, out_dict):
        """Recursively collect labeled scalar values from a DPG item tree."""
        try:
            children = dpg.get_item_children(item_id, slot=1)
        except Exception:
            return
        if not children:
            return
        for child in children:
            try:
                val = dpg.get_value(child)
                lbl = dpg.get_item_label(child)
                # Keep floats, ints, bools, and short strings (mode dropdowns etc.)
                if val is not None and lbl:
                    if isinstance(val, (int, float, bool)):
                        out_dict[lbl] = val
                    elif isinstance(val, str) and 0 < len(val) <= 40:
                        out_dict[lbl] = val
            except Exception:
                pass
            self._scan_values(child, out_dict)

    # ------------------------------------------------------------------
    # Image helper
    # ------------------------------------------------------------------

    def _to_thumb(self, img_array, w, h):
        """Convert a float32 RGB numpy image to a uint8 RGB thumbnail."""
        uint8 = (np.clip(img_array, 0.0, 1.0) * 255).astype(np.uint8)
        if len(uint8.shape) == 2:                    # grayscale → RGB
            uint8 = np.dstack([uint8, uint8, uint8])
        return cv2.resize(uint8, (w, h), interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------------
    # PIL renderer (preferred — clean text)
    # ------------------------------------------------------------------

    def _render_pil(self):
        from PIL import Image, ImageDraw, ImageFont

        TW   = self.THUMB_W
        TH   = self.THUMB_H
        TXTW = self.TEXT_W
        PAD  = self.PAD
        LH   = self.LINE_H

        # Try to load a system font; fall back to PIL default
        try:
            fnt      = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", self.FONT_SZ)
            fnt_bold = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", self.FONT_SZ + 2)
        except Exception:
            fnt = fnt_bold = ImageFont.load_default()

        # ---- Pre-calculate row heights ----
        rows = []
        for snap in self._snapshots:
            lines = self._build_lines(snap)
            text_h  = len(lines) * LH + PAD * 2
            row_h   = max(TH + PAD * 2 + LH, text_h)   # LH extra for "BEFORE/AFTER" labels
            rows.append((snap, lines, row_h))

        total_w = PAD + TW + PAD + TW + PAD + TXTW + PAD
        total_h = sum(r[2] for r in rows) + PAD

        canvas = Image.new("RGB", (total_w, total_h), (28, 28, 28))
        draw   = ImageDraw.Draw(canvas)

        y = PAD
        for snap, lines, row_h in rows:

            # Before thumbnail
            bef = Image.fromarray(self._to_thumb(snap["before"], TW, TH))
            canvas.paste(bef, (PAD, y))
            draw.text((PAD, y + TH + 2), "BEFORE", fill=(140, 140, 140), font=fnt)

            # After thumbnail
            aft = Image.fromarray(self._to_thumb(snap["after"], TW, TH))
            canvas.paste(aft, (PAD * 2 + TW, y))
            draw.text((PAD * 2 + TW, y + TH + 2), "AFTER", fill=(140, 140, 140), font=fnt)

            # Settings text column
            tx = PAD * 3 + TW * 2
            ty = y
            for (text, color, bold) in lines:
                draw.text((tx, ty), text, fill=color, font=(fnt_bold if bold else fnt))
                ty += LH

            # Divider line between rows
            draw.line([(0, y + row_h - 1), (total_w, y + row_h - 1)],
                      fill=(60, 60, 60), width=1)
            y += row_h

        self._write_file(np.array(canvas))

    def _build_lines(self, snap):
        """
        Return a list of (text, RGB-color, bold) tuples for the settings
        column of one snapshot row.
        """
        lines = []
        lines.append((f"SNAPSHOT {snap['index']}", (255, 200, 60), True))
        for node_label, values in snap["settings"]:
            lines.append((f"  \u25ba {node_label}", (100, 200, 255), True))
            for k, v in values.items():
                if isinstance(v, float):
                    lines.append((f"      {k}: {v:.3f}", (210, 210, 210), False))
                elif isinstance(v, bool):
                    lines.append((f"      {k}: {'on' if v else 'off'}", (210, 210, 210), False))
                else:
                    lines.append((f"      {k}: {v}", (210, 210, 210), False))
        return lines

    # ------------------------------------------------------------------
    # OpenCV fallback renderer
    # ------------------------------------------------------------------

    def _render_cv2(self):
        TW   = self.THUMB_W
        TH   = self.THUMB_H
        TXTW = self.TEXT_W
        PAD  = self.PAD
        ROW_H = TH + PAD * 3
        FNT   = cv2.FONT_HERSHEY_SIMPLEX

        total_w = PAD + TW + PAD + TW + PAD + TXTW + PAD
        total_h = ROW_H * len(self._snapshots) + PAD
        canvas  = np.full((total_h, total_w, 3), 28, dtype=np.uint8)

        for i, snap in enumerate(self._snapshots):
            y = i * ROW_H + PAD

            bef = self._to_thumb(snap["before"], TW, TH)
            canvas[y:y+TH, PAD:PAD+TW] = bef[:, :, ::-1]   # RGB→BGR for cv2

            aft = self._to_thumb(snap["after"], TW, TH)
            canvas[y:y+TH, PAD*2+TW:PAD*2+TW*2] = aft[:, :, ::-1]

            tx = PAD * 3 + TW * 2
            ty = y + 12
            cv2.putText(canvas, f"SNAP {snap['index']}", (tx, ty),
                        FNT, 0.4, (255, 200, 60), 1)
            ty += 14
            for node_label, values in snap["settings"]:
                cv2.putText(canvas, f"[{node_label}]", (tx, ty),
                            FNT, 0.35, (100, 200, 255), 1)
                ty += 12
                for k, v in list(values.items())[:5]:
                    txt = (f"{k[:14]}: {v:.3f}" if isinstance(v, float)
                           else f"{k[:14]}: {v}")
                    cv2.putText(canvas, txt, (tx + 8, ty),
                                FNT, 0.3, (200, 200, 200), 1)
                    ty += 11
                if ty > y + ROW_H - 10:
                    break

        # Convert RGB canvas to BGR for imwrite
        self._write_file(canvas)

    # ------------------------------------------------------------------
    # File writer shared by both renderers
    # ------------------------------------------------------------------

    def _write_file(self, img_array):
        base   = os.path.dirname(
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "snapshots")
        os.makedirs(folder, exist_ok=True)
        filename = f"contact_sheet_{int(time.time())}.png"
        path     = os.path.join(folder, filename)

        # img_array arrives as RGB uint8 from PIL or RGB uint8 from cv2 fallback
        bgr = img_array[:, :, ::-1] if img_array.ndim == 3 else img_array
        cv2.imwrite(path, bgr)
        print(f"Contact sheet saved → {path}")
        dpg.set_value(self.count_id, f"Saved: {filename}")


# =============================================================================
# MOTION / TEMPORAL TOOLS
# =============================================================================

class OpticalFlowNode(BaseNode):
    """
    Optical Flow
    ------------
    Measures how pixels move between consecutive frames using OpenCV's
    Farneback dense optical flow algorithm.  The motion is visualized as
    a color image:
      - Hue    = direction of movement (which way pixels are going)
      - Value  = magnitude  (how fast/far they are moving)

    You can also switch to "Magnitude Only" mode, which outputs a B&W
    image — bright pixels are moving, dark pixels are still.  This is
    useful for feeding into the point cloud: the resulting geometry
    encodes motion rather than light.

    PARAMETERS:
      Mode          — "Color (HSV flow)" or "Magnitude (B&W)"
      Flow Scale    — multiplier on magnitude brightness for visibility.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()
        self.scale_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Frame In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Optical Flow")
            dpg.add_combo(["Color (HSV flow)", "Magnitude (B&W)"],
                          label="Mode", default_value="Color (HSV flow)", width=160, tag=self.mode_id)
            dpg.add_slider_float(label="Flow Scale", default_value=3.0,
                                 min_value=0.1, max_value=20.0, width=120, tag=self.scale_id)

        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Flow Out")

        # Internal state — previous frame kept between calls
        self._prev_gray = None

    def reset(self, sender=None, data=None):
        self._prev_gray   = None
        self._last_output = None

    def process(self, input_image):
        if input_image is None:
            return None

        # Convert to uint8 grayscale for flow calculation
        if len(input_image.shape) == 3:
            gray_f = np.mean(input_image[:, :, :3], axis=2)
        else:
            gray_f = input_image
        gray8 = (np.clip(gray_f, 0, 1) * 255).astype(np.uint8)

        # Need two frames — return blank on first frame
        if self._prev_gray is None or self._prev_gray.shape != gray8.shape:
            self._prev_gray = gray8
            return np.zeros_like(input_image[:, :, :3] if len(input_image.shape) == 3
                                 else np.stack([input_image] * 3, axis=2))

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray8,
            None,       # flow output (computed internally)
            0.5,        # pyr_scale
            3,          # levels
            15,         # winsize
            3,          # iterations
            5,          # poly_n
            1.2,        # poly_sigma
            0           # flags
        )
        self._prev_gray = gray8

        scale = dpg.get_value(self.scale_id)
        mode  = dpg.get_value(self.mode_id)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        if mode == "Magnitude (B&W)":
            bright = np.clip(mag * scale / 30.0, 0, 1).astype(np.float32)
            return np.dstack([bright, bright, bright])
        else:
            # HSV color: hue = direction, saturation = full, value = magnitude
            hsv = np.zeros((gray8.shape[0], gray8.shape[1], 3), dtype=np.float32)
            hsv[..., 0] = ang * (180.0 / (2 * np.pi))   # 0–180 for cv2 HSV
            hsv[..., 1] = 1.0
            hsv[..., 2] = np.clip(mag * scale / 30.0, 0, 1)
            # Convert HSV→RGB via uint8 intermediary
            hsv8 = (hsv * np.array([1, 255, 255])).astype(np.uint8)
            rgb8  = cv2.cvtColor(hsv8, cv2.COLOR_HSV2RGB)
            return (rgb8 / 255.0).astype(np.float32)


class TemporalVarianceNode(BaseNode):
    """
    Temporal Variance
    -----------------
    Buffers the last N frames and computes per-pixel statistical variance.
    High variance (bright output) = pixels that changed a lot — moving
    objects, bubbles, flickering light.
    Low variance (dark output)   = stable background.

    This is different from accumulation: accumulation tells you *that*
    something happened; variance shows you *where* change happened, and
    how much.  Send it to the point cloud and you get geometry that
    represents the most active regions of the footage.

    PARAMETERS:
      Buffer Size   — number of frames to hold (more = smoother but slower).
      Boost         — multiply variance to make it more visible.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.buf_id     = dpg.generate_uuid()
        self.boost_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Frame In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Temporal Variance")
            dpg.add_slider_int(label="Buffer Size", default_value=15,
                               min_value=2, max_value=60, width=120, tag=self.buf_id)
            dpg.add_slider_float(label="Boost", default_value=5.0,
                                 min_value=0.1, max_value=50.0, width=120, tag=self.boost_id)

        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Variance Out")

        self._buffer = deque()

    def reset(self, sender=None, data=None):
        self._buffer.clear()
        self._last_output = None

    def process(self, input_image):
        if input_image is None:
            return None

        buf_size = dpg.get_value(self.buf_id)
        boost    = dpg.get_value(self.boost_id)

        # Work in grayscale — half the memory of RGB
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2).astype(np.float32)
        else:
            gray = input_image.astype(np.float32)

        self._buffer.append(gray)
        # Trim immediately if slider was reduced — don't let stale frames linger
        while len(self._buffer) > buf_size:
            self._buffer.popleft()

        if len(self._buffer) < 2:
            return np.zeros((*gray.shape, 3), dtype=np.float32)

        stack  = np.stack(list(self._buffer), axis=0)   # (N, H, W)
        var    = np.var(stack, axis=0)                   # (H, W)
        bright = np.clip(var * boost, 0, 1).astype(np.float32)
        return np.dstack([bright, bright, bright])


class TemporalColorMapNode(BaseNode):
    """
    Temporal Color Map
    ------------------
    Buffers N frames and paints each frame's contribution in a different
    color based on its age — early frames get one color, late frames get
    another, with a smooth gradient in between.

    The result shows *when* things happened as color: you can see time
    unfolding across the image in hue.  Great for visualizing bubble
    trajectories, motion arcs, or any change that moves through space.

    PARAMETERS:
      Buffer Size   — how many frames to blend together.
      Early Color   — color assigned to the oldest frame (R, G, B sliders).
      Late Color    — color assigned to the newest frame.
      Blend Mode    — "Max (Lightest wins)" or "Add (Accumulate)".
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.buf_id     = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        # Early color (R, G, B)
        self.er_id = dpg.generate_uuid()
        self.eg_id = dpg.generate_uuid()
        self.eb_id = dpg.generate_uuid()
        # Late color (R, G, B)
        self.lr_id = dpg.generate_uuid()
        self.lg_id = dpg.generate_uuid()
        self.lb_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Frame In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Temporal Color Map")
            dpg.add_slider_int(label="Buffer Size", default_value=20,
                               min_value=2, max_value=200, width=120, tag=self.buf_id)
            dpg.add_combo(["Max (Lightest wins)", "Add (Accumulate)"],
                          label="Blend Mode", default_value="Max (Lightest wins)", width=160, tag=self.mode_id)

            dpg.add_text("Early Color (oldest frame)")
            dpg.add_slider_float(label="R##e", default_value=0.0, max_value=1.0,
                                 width=110, tag=self.er_id)
            dpg.add_slider_float(label="G##e", default_value=0.2, max_value=1.0,
                                 width=110, tag=self.eg_id)
            dpg.add_slider_float(label="B##e", default_value=1.0, max_value=1.0,
                                 width=110, tag=self.eb_id)

            dpg.add_text("Late Color (newest frame)")
            dpg.add_slider_float(label="R##l", default_value=1.0, max_value=1.0,
                                 width=110, tag=self.lr_id)
            dpg.add_slider_float(label="G##l", default_value=0.2, max_value=1.0,
                                 width=110, tag=self.lg_id)
            dpg.add_slider_float(label="B##l", default_value=0.0, max_value=1.0,
                                 width=110, tag=self.lb_id)

        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Map Out")

        self._buffer = deque()   # stores grayscale frames only — 3x less RAM than RGB

    def reset(self, sender=None, data=None):
        self._buffer.clear()
        self._last_output = None

    def process(self, input_image):
        if input_image is None:
            return None

        buf_size = dpg.get_value(self.buf_id)
        mode     = dpg.get_value(self.mode_id)
        if buf_size is None:
            return getattr(self, '_last_output', None)

        # Store grayscale brightness as float16 — halves RAM vs float32,
        # so you can run a 200-frame buffer for the same cost as a 100-frame one.
        # Math still happens in float32 during the blend loop below.
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2).astype(np.float16)
        else:
            gray = input_image.astype(np.float16)

        # Only collect a new frame when the pipeline is actually advancing
        # (playing forward). Scrubs, refreshes, and parameter tweaks re-use
        # whatever is already in the buffer without adding duplicate frames,
        # which was causing triple-accumulation and color blowout.
        if BaseNode._advancing or not self._buffer:
            self._buffer.append(gray)
        # Trim immediately when slider is reduced — frees RAM right away
        while len(self._buffer) > buf_size:
            self._buffer.popleft()

        n = len(self._buffer)
        if n < 1:
            return np.zeros((*gray.shape, 3), dtype=np.float32)

        early = np.array([dpg.get_value(self.er_id),
                          dpg.get_value(self.eg_id),
                          dpg.get_value(self.eb_id)], dtype=np.float32)
        late  = np.array([dpg.get_value(self.lr_id),
                          dpg.get_value(self.lg_id),
                          dpg.get_value(self.lb_id)], dtype=np.float32)

        # Process one frame at a time to avoid the (N, H, W, 3) giant intermediate
        # array that the vectorized approach creates — for 50 frames at 1080p that
        # was ~1.2 GB allocated every pipeline tick, bottlenecking on RAM bandwidth.
        canvas = np.zeros((*gray.shape, 3), dtype=np.float32)
        tmp    = np.empty((*gray.shape, 3), dtype=np.float32)
        t_vals = np.linspace(0.0, 1.0, n, dtype=np.float32)
        add_mode = (mode == "Add (Accumulate)")

        for i, frame in enumerate(self._buffer):
            color = early * (1.0 - t_vals[i]) + late * t_vals[i]   # (3,)
            np.multiply(frame[:, :, np.newaxis].astype(np.float32), color, out=tmp)
            if add_mode:
                np.add(canvas, tmp, out=canvas)
            else:
                np.maximum(canvas, tmp, out=canvas)

        return np.clip(canvas, 0, 1).astype(np.float32)


class ColorApplyNode(BaseNode):
    """
    Color Apply
    -----------
    Puts your original photo colors back into a grayscale mask or
    processed image, with smooth alpha compositing over a background color.

    TWO INPUTS:
      Mask In   — the grayscale result of your processing chain
                  (edges, accumulator, distance field, etc.).
                  Bright pixels = "show color", dark pixels = "show background".
      Color In  — the original full-color photo from your loader.

    HOW IT WORKS:
      The mask's brightness is used as an alpha to fade smoothly between
      the background color and the blended color result.  There is no hard
      cutoff — even very dim mask pixels fade toward the background rather
      than going black.

      Alpha      — cleanest linear fade: bg*(1-mask) + color*mask.
                   Use this with a white background to build color up from
                   white as the accumulator fills in.
      Multiply   — mask brightness × color, then composited over bg.
                   Dark mask areas blend back toward the background.
      Screen     — inverts, multiplies, inverts back.  Lightens the result;
                   bright mask areas become very vivid.
      Overlay    — combines Multiply and Screen.  Keeps midtones.
      Color Only — color photo wherever mask > 0, background elsewhere.

    BACKGROUND:
      Set to white for a light paper / watercolor look.
      Set to black for a dark glow look.
      Click "White BG" / "Black BG" buttons for quick presets.

    TYPICAL SETUP:
      ImageSequence → EdgeFinder → [accumulator] → Mask In
      ImageSequence ─────────────────────────────→ Color In
      ColorApply → Viewer / Exporter
    """

    def build_ui(self):
        self.mask_id     = dpg.generate_uuid()
        self.color_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.mode_id     = dpg.generate_uuid()
        self.strength_id = dpg.generate_uuid()
        self.bg_color_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask In (grayscale)")

        with dpg.node_attribute(tag=self.color_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Color In (photo)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Apply")
            dpg.add_combo(
                ["Alpha", "Multiply", "Screen", "Overlay", "Color Only", "Mask Only"],
                default_value="Alpha", label="Mode",
                width=130, tag=self.mode_id
            )
            dpg.add_slider_float(
                label="Strength", default_value=1.0,
                min_value=0.0, max_value=2.0,
                width=130, tag=self.strength_id
            )
            dpg.add_text("Background Color:")
            dpg.add_color_edit(
                default_value=(255, 255, 255, 255),
                tag=self.bg_color_id, width=130,
                no_alpha=True
            )
            with dpg.group(horizontal=True):
                dpg.add_button(label="White BG", width=60,
                               callback=lambda: dpg.set_value(self.bg_color_id, (255, 255, 255, 255)))
                dpg.add_button(label="Black BG", width=60,
                               callback=lambda: dpg.set_value(self.bg_color_id, (0, 0, 0, 255)))

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Out")

    def process(self, mask, color):
        if mask is None and color is None:
            return None

        # If only one input is connected, pass it through unchanged
        if color is None:
            return mask
        if mask is None:
            return color

        # Ensure both are float32 0-1
        m = np.clip(mask.astype(np.float32),  0.0, 1.0)
        c = np.clip(color.astype(np.float32), 0.0, 1.0)

        # Ensure color is RGB (3-channel)
        if c.ndim == 2:
            c = np.dstack([c, c, c])
        elif c.shape[2] > 3:
            c = c[:, :, :3]

        # Ensure mask is single-channel luminance then broadcast to 3ch
        if m.ndim == 3:
            lum = np.mean(m[:, :, :3], axis=2)
        else:
            lum = m

        # Resize mask to match color if shapes differ
        if lum.shape != c.shape[:2]:
            lum = cv2.resize(lum, (c.shape[1], c.shape[0]),
                             interpolation=cv2.INTER_LINEAR)

        lum3 = lum[:, :, np.newaxis]  # (H, W, 1) for broadcasting

        mode     = dpg.get_value(self.mode_id)
        strength = dpg.get_value(self.strength_id)

        rgba = dpg.get_value(self.bg_color_id)
        bg = np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)

        # Mask Only — raw grayscale mask, no color
        if mode == "Mask Only":
            return np.clip(np.dstack([lum, lum, lum]), 0.0, 1.0).astype(np.float32)

        # Color Only — full photo colour where mask is bright, background where dark.
        # Strength sharpens the cutoff: >1 pushes toward hard edge, <1 softens.
        if mode == "Color Only":
            alpha  = np.clip(lum3 * strength, 0.0, 1.0)
            result = bg * (1.0 - alpha) + c * alpha
            return np.clip(result, 0.0, 1.0).astype(np.float32)

        if mode == "Alpha":
            result = c
        elif mode == "Multiply":
            result = c * lum3
        elif mode == "Screen":
            result = 1.0 - (1.0 - c) * (1.0 - lum3)
        elif mode == "Overlay":
            low  = 2.0 * c * lum3
            high = 1.0 - 2.0 * (1.0 - c) * (1.0 - lum3)
            result = np.where(lum3 < 0.5, low, high)
        else:
            result = c

        # Strength: lerp between the color source and the mode result
        if strength != 1.0:
            result = c + (result - c) * strength

        result = np.clip(result, 0.0, 1.0)

        # Soft alpha composite over background using mask luminance.
        result = bg * (1.0 - lum3) + result * lum3

        return np.clip(result, 0.0, 1.0).astype(np.float32)


class ColorReplaceNode(BaseNode):
    """
    Color Replace
    -------------
    Finds pixels that match a SOURCE colour and replaces them with a TARGET
    colour, while keeping full control over how much luminance / texture is
    preserved.

    TYPICAL USE — fog / haze colour correction:
      After Fog Reveal the image may have a colour cast or bleached areas.
      Pick the cast colour as Source, your desired sky/ground colour as
      Target, and set Mode to Luminance Preserve.  The fog gradient and all
      the edges behind it stay intact; only the hue/chroma shifts to your
      chosen colour.

    INPUTS:
      Image In  — any RGB image.

    CONTROLS:
      Source Colour — the colour to find (eyedrop the fog / cast area).
      Target Colour — the colour to replace it with.
      Tolerance     — how broadly to match around the source colour.
                      Low = only very close matches replaced.
                      High = wider region affected.
      Strength      — 0 = no change, 1 = full replace.
      Mode:
        Luminance Preserve — keeps L from the original and only swaps the
                             colour channels.  Fog texture, gradients, and
                             edges remain visible.  Best for fog / haze.
        Flat Replace       — fills matched pixels with the target colour
                             directly.  Good for solid-colour regions.
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.src_color_id  = dpg.generate_uuid()
        self.tgt_color_id  = dpg.generate_uuid()
        self.tolerance_id  = dpg.generate_uuid()
        self.strength_id   = dpg.generate_uuid()
        self.mode_id       = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Replace")
            dpg.add_separator()
            dpg.add_text("Source Colour  (find this)")
            dpg.add_color_picker(
                tag=self.src_color_id,
                default_value=(200, 200, 200, 255),
                width=200, no_alpha=True,
                display_rgb=True, picker_mode=dpg.mvColorPicker_bar
            )
            dpg.add_separator()
            dpg.add_text("Target Colour  (replace with)")
            dpg.add_color_picker(
                tag=self.tgt_color_id,
                default_value=(100, 140, 200, 255),
                width=200, no_alpha=True,
                display_rgb=True, picker_mode=dpg.mvColorPicker_bar
            )
            dpg.add_separator()
            dpg.add_slider_float(label="Tolerance", tag=self.tolerance_id,
                                 default_value=0.15, min_value=0.01, max_value=1.0,
                                 width=170)
            dpg.add_text("  ^ how broadly to match source colour",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Strength", tag=self.strength_id,
                                 default_value=1.0, min_value=0.0, max_value=1.0,
                                 width=170)
            dpg.add_combo(label="Mode", tag=self.mode_id, width=150,
                          items=["Luminance Preserve", "Flat Replace"],
                          default_value="Luminance Preserve")

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out")

    def process(self, img):
        import cv2
        if img is None:
            return None
        if self.is_bypassed():
            return img

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        if src.ndim == 2:
            src = np.dstack([src, src, src])
        elif src.shape[2] > 3:
            src = src[:, :, :3]

        raw_src = dpg.get_value(self.src_color_id)
        raw_tgt = dpg.get_value(self.tgt_color_id)
        tolerance = float(dpg.get_value(self.tolerance_id))
        strength  = float(dpg.get_value(self.strength_id))
        mode      = dpg.get_value(self.mode_id)

        src_rgb = np.array([raw_src[0], raw_src[1], raw_src[2]], dtype=np.float32) / 255.0
        tgt_rgb = np.array([raw_tgt[0], raw_tgt[1], raw_tgt[2]], dtype=np.float32) / 255.0

        # Convert image and source colour to LAB for perceptual distance
        src8 = (src * 255.0).astype(np.uint8)
        lab  = cv2.cvtColor(src8, cv2.COLOR_RGB2Lab).astype(np.float32)

        sc8  = np.array([[[int(src_rgb[0]*255), int(src_rgb[1]*255),
                           int(src_rgb[2]*255)]]], dtype=np.uint8)
        src_lab = cv2.cvtColor(sc8, cv2.COLOR_RGB2Lab).astype(np.float32)[0, 0]

        # Per-pixel LAB distance → soft selection mask
        dist = np.sqrt(np.sum((lab - src_lab) ** 2, axis=2))
        tol_scale = max(1.0, tolerance * 200.0)
        mask = np.clip(1.0 - dist / tol_scale, 0.0, 1.0) * strength

        if mode == "Luminance Preserve":
            tc8 = np.array([[[int(tgt_rgb[0]*255), int(tgt_rgb[1]*255),
                              int(tgt_rgb[2]*255)]]], dtype=np.uint8)
            tgt_lab = cv2.cvtColor(tc8, cv2.COLOR_RGB2Lab).astype(np.float32)[0, 0]

            # Blend only the A and B (colour) channels; L stays untouched
            result_lab = lab.copy()
            result_lab[..., 1] = lab[..., 1] * (1.0 - mask) + tgt_lab[1] * mask
            result_lab[..., 2] = lab[..., 2] * (1.0 - mask) + tgt_lab[2] * mask

            result8 = cv2.cvtColor(
                np.clip(result_lab, 0, 255).astype(np.uint8), cv2.COLOR_Lab2RGB
            )
            result = result8.astype(np.float32) / 255.0
        else:
            # Flat: blend RGB toward target colour
            result = src * (1.0 - mask[..., np.newaxis]) + tgt_rgb * mask[..., np.newaxis]

        return np.clip(result, 0.0, 1.0).astype(np.float32)


class ColorAnalysisNode(BaseNode):
    """
    Color Analysis Gallery
    ----------------------
    A scrollable collection of color-space analysis filters. Each mode outputs
    a grayscale map (all three channels equal) that highlights one specific
    property of the input image. Use it to understand scene content before
    routing into masks, thresholds, or geometry nodes.

    MODES
    -----
    Luminance      — perceived brightness (BT.601 weights)
    Red            — raw red channel
    Green          — raw green channel
    Blue           — raw blue channel
    Red Fraction   — R/(R+G+B): warm-light isolation; stable even when
                     overall brightness changes (good for warm fog/haze)
    Green Fraction — G/(R+G+B)
    Blue Fraction  — B/(R+G+B)
    Blue Chroma    — B minus mean(RGB): strips overall brightness from blue.
                     Yellow lit or shadowed → near zero. Genuine blue or
                     blue-tinted sky/fog → positive. Neutral fog → zero.
                     Exceptional for isolating cast shadows on coloured walls.
    Saturation     — HSV saturation: zero for grays/fog, high for vivid colour
    Sat Inverse    — 1 − Saturation: neutral, foggy, or washed-out areas
                     appear bright. The complement of Saturation.
    Hue            — HSV hue normalised 0–1 (red=0, green=0.33, blue=0.66)
    Value          — HSV value (max of R,G,B)
    LAB L          — perceptual lightness (CIE L*a*b*)
    LAB A          — green(−) to red(+) axis, shifted to 0–1
    LAB B          — blue(−) to yellow(+) axis, shifted to 0–1
    Shadow Mask    — pixels that are BOTH dark AND desaturated; isolates
                     neutral shadows, fog, and overcast regions
    Fog Mask       — pixels that are BOTH bright AND desaturated; isolates
                     fog, mist, haze, overcast sky. Use Invert to suppress
                     the fog and reveal scene content beneath it.
    Chroma         — Saturation × Value: only pixels that are BOTH coloured
                     AND lit survive. Fog (desaturated) goes black. Dark
                     shadows (low value) go black. Useful for separating
                     leaf shadows (dark) from lit coloured surfaces.
    Retinex        — single-scale (fast): divides out illumination to reveal
                     surface reflectance independent of lighting

    CONTROLS
    --------
    Invert    — flips the output (bright→dark, dark→bright).
                Fog Mask + Invert = see into fog (fog suppressed to black).
    Normalize — stretches the output range to fill 0–1 (auto-contrast).
                Note: avoid Normalize on Hue — hue is a circular angle and
                stretching it scrambles its meaning.
    """

    _MODES = [
        "Luminance",
        "Red", "Green", "Blue",
        "Red Fraction", "Green Fraction", "Blue Fraction",
        "Blue Chroma",
        "Saturation", "Sat Inverse",
        "Chroma",
        "Hue", "Value",
        "LAB L", "LAB A", "LAB B",
        "Shadow Mask", "Fog Mask",
        "Retinex",
    ]

    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.passthru_id  = dpg.generate_uuid()
        self.mode_id      = dpg.generate_uuid()
        self.invert_id    = dpg.generate_uuid()
        self.normalize_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Analysis Gallery")
            dpg.add_combo(self._MODES, label="Mode",
                          default_value="Luminance", width=150, tag=self.mode_id)
            dpg.add_separator()
            with dpg.group(horizontal=True):
                dpg.add_checkbox(label="Invert",    tag=self.invert_id)
                dpg.add_checkbox(label="Normalize", tag=self.normalize_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Map Out")

        with dpg.node_attribute(tag=self.passthru_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Original Out")

    # ------------------------------------------------------------------
    def process(self, img_in):
        if img_in is None:
            return None

        img = np.clip(img_in.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.ndim != 3 or img.shape[2] < 3:
            return None
        if img.shape[2] > 3:
            img = img[:, :, :3]

        mode = dpg.get_value(self.mode_id)
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        if mode == "Luminance":
            out = 0.299 * R + 0.587 * G + 0.114 * B

        elif mode == "Red":
            out = R
        elif mode == "Green":
            out = G
        elif mode == "Blue":
            out = B

        elif mode == "Red Fraction":
            total = R + G + B
            out = np.where(total > 0.0, R / (total + 1e-6), 0.0)
        elif mode == "Green Fraction":
            total = R + G + B
            out = np.where(total > 0.0, G / (total + 1e-6), 0.0)
        elif mode == "Blue Fraction":
            total = R + G + B
            out = np.where(total > 0.0, B / (total + 1e-6), 0.0)

        elif mode == "Blue Chroma":
            # B minus scene mean, shifted so neutral (B=mean) = 0.5.
            # Blue-excess → bright (>0.5). Red/yellow-excess → dark (<0.5).
            # Neutral fog sits at mid-gray; yellow wall goes black.
            mean = (R + G + B) / 3.0
            out  = np.clip((B - mean) + 0.5, 0.0, 1.0)

        elif mode == "Saturation":
            # Float32 input: OpenCV gives H=0-360, S=0-1, V=0-1 — no uint8 quantization
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            out = hsv[:, :, 1]

        elif mode == "Sat Inverse":
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            out = 1.0 - hsv[:, :, 1]

        elif mode == "Hue":
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            # Weight by saturation — unstable hue on near-gray pixels causes
            # random noise boxes; this fades low-saturation areas to black.
            out = (hsv[:, :, 0] / 360.0) * hsv[:, :, 1]

        elif mode == "Value":
            out = np.max(img, axis=2)

        elif mode == "LAB L":
            # Float32 input: L=0-100, A/B=-127 to 127 — full precision
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
            out = lab[:, :, 0] / 100.0

        elif mode == "LAB A":
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
            out = (lab[:, :, 1] + 128.0) / 256.0   # center 0 → 0.5

        elif mode == "LAB B":
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
            out = (lab[:, :, 2] + 128.0) / 256.0

        elif mode == "Chroma":
            # Saturation × Value — only coloured AND lit pixels survive.
            # Fog (low sat) → 0. Dark shadows (low val) → 0. Coloured lit
            # surfaces stay. Great for separating leaf shadows from surfaces.
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            out = hsv[:, :, 1] * hsv[:, :, 2]

        elif mode == "Shadow Mask":
            lum = 0.299 * R + 0.587 * G + 0.114 * B
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            sat = hsv[:, :, 1]
            out = np.clip((1.0 - lum) * (1.0 - sat), 0.0, 1.0)

        elif mode == "Fog Mask":
            # Bright AND desaturated = fog, mist, haze, overcast.
            # Use Invert to suppress the fog region (see into it).
            lum = 0.299 * R + 0.587 * G + 0.114 * B
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            sat = hsv[:, :, 1]
            out = np.clip(lum * (1.0 - sat), 0.0, 1.0)

        elif mode == "Retinex":
            # Single-scale Retinex — fast illumination removal
            eps    = 1.0 / 255.0
            lum    = 0.299 * R + 0.587 * G + 0.114 * B + eps
            blurred = cv2.GaussianBlur(lum, (0, 0), 30.0)
            retinex = np.log(lum + eps) - np.log(blurred + eps)
            # Normalize log result to 0-1
            lo, hi = retinex.min(), retinex.max()
            out = (retinex - lo) / (hi - lo + 1e-6)

        else:
            out = np.zeros(img.shape[:2], dtype=np.float32)

        # Normalize (auto-contrast) before invert so invert works on full range
        if dpg.get_value(self.normalize_id):
            lo, hi = out.min(), out.max()
            if hi - lo > 1e-6:
                out = (out - lo) / (hi - lo)

        if dpg.get_value(self.invert_id):
            out = 1.0 - out

        out = np.clip(out, 0.0, 1.0).astype(np.float32)
        return np.dstack([out, out, out])


class ColorBleedNode(BaseNode):
    """
    Color Bleed
    -----------
    Bleeds selected pixels outward like wet watercolor spreading on paper.

    Connect a mask (from ColorMask, Threshold, etc.) to Paint Mask to
    explicitly choose which pixels spread.  Without a mask the node falls
    back to brightness-based selection (BG Threshold / BG Color).

    Color is spread by normalised Gaussian diffusion: paint pixels push
    their colour outward; background pixels receive the weighted-average
    colour of nearby paint pixels, then that colour fades toward the
    chosen BG fill (white or black) with distance.

    INPUTS:
      Image In       — source image
      Paint Mask     — (opt) white = source pixels that bleed outward
      Draw Zone      — (opt) white = where the bleed is applied;
                       original image passes through outside this zone

    PARAMETERS:
      BG Color     — what the bleed fades toward: White or Black.
      BG Threshold — when no Paint Mask is connected, pixels brighter
                     (White BG) or darker (Black BG) than this are
                     treated as background.
      Bleed (px)   — how far the colour spreads before fading out.
      Falloff      — steepness of the fade.  1 = natural exp decay.
    """

    def build_ui(self):
        self.input_id      = dpg.generate_uuid()
        self.paint_mask_id = dpg.generate_uuid()
        self.mask_id       = dpg.generate_uuid()
        self.output_id     = dpg.generate_uuid()
        self.bg_color_id   = dpg.generate_uuid()
        self.bg_thresh_id  = dpg.generate_uuid()
        self.bleed_id      = dpg.generate_uuid()
        self.falloff_id    = dpg.generate_uuid()
        # kept for session compat
        self.soften_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(tag=self.paint_mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Paint Mask (opt)")

        with dpg.node_attribute(tag=self.mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Draw Zone (opt)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Bleed")
            dpg.add_combo(["Fade to White", "Fade to Black"],
                          default_value="Fade to White", label="BG Color",
                          width=130, tag=self.bg_color_id)
            dpg.add_slider_float(label="BG Threshold", default_value=0.85,
                                 min_value=0.0, max_value=1.0, width=140,
                                 tag=self.bg_thresh_id)
            dpg.add_text("  (ignored when Paint Mask is connected)",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_slider_int(label="Bleed (px)", default_value=40,
                               min_value=1, max_value=400, width=140,
                               tag=self.bleed_id)
            dpg.add_slider_float(label="Falloff", default_value=1.0,
                                 min_value=0.1, max_value=5.0, width=140,
                                 tag=self.falloff_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Bleed Out")

    @staticmethod
    def _spread_color(img, fg3, bleed_px):
        """Gaussian-normalised colour diffusion: spreads paint outward."""
        color_src = img * fg3
        # Box blur x3 ≈ Gaussian; O(n) regardless of radius
        r = max(int(bleed_px) * 2 + 1, 3)
        out_c = color_src.copy()
        out_m = fg3[:, :, 0].copy()
        for _ in range(3):
            out_c = cv2.blur(out_c, (r, r))
            out_m = cv2.blur(out_m, (r, r))
        safe = np.maximum(out_m, 1e-6)[:, :, np.newaxis]
        return np.clip(out_c / safe, 0.0, 1.0).astype(np.float32)

    def process(self, img, paint_mask_in=None, zone_in=None):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        h, w      = img.shape[:2]
        bg_color  = dpg.get_value(self.bg_color_id)
        bg_thresh = float(dpg.get_value(self.bg_thresh_id))
        bleed_px  = max(1.0, float(dpg.get_value(self.bleed_id)))
        falloff   = max(0.1, float(dpg.get_value(self.falloff_id)))

        # --- Determine which pixels are "paint" (source of the bleed) ---
        if paint_mask_in is not None:
            pm = np.clip(paint_mask_in.astype(np.float32), 0.0, 1.0)
            if pm.ndim == 3:
                pm = np.mean(pm, axis=2)
            fg_mask = pm > 0.5
        else:
            lum = np.mean(img, axis=2)
            if bg_color == "Fade to White":
                fg_mask = lum < bg_thresh      # paint = non-white pixels
            else:
                fg_mask = lum >= (1.0 - bg_thresh)  # paint = non-black pixels

        if not fg_mask.any():
            return img

        # --- Background fill colour ---
        if bg_color == "Fade to White":
            bg_fill = np.ones((h, w, 3), np.float32)
        else:
            bg_fill = np.zeros((h, w, 3), np.float32)

        fg3 = fg_mask[:, :, np.newaxis].astype(np.float32)

        # --- Spread paint colour outward via normalised blur ---
        nearest = self._spread_color(img, fg3, bleed_px)

        # --- Distance from each background pixel to nearest paint pixel ---
        inv_u8  = (~fg_mask).astype(np.uint8) * 255
        dist    = cv2.distanceTransform(inv_u8, cv2.DIST_L2, 5)
        sigma   = max(bleed_px / falloff, 1.0)
        fade    = np.exp(-dist / sigma).astype(np.float32)[:, :, np.newaxis]

        # Bleed colour: paint colour near paint, bg_fill far from paint
        bleed_rgb = nearest * fade + bg_fill * (1.0 - fade)

        # Compose: paint pixels stay; background gets the bleed
        result = img * fg3 + bleed_rgb * (1.0 - fg3)

        # --- Draw Zone: restrict effect to masked area ---
        if zone_in is not None:
            z = np.clip(zone_in.astype(np.float32), 0.0, 1.0)
            if z.ndim == 3:
                z = np.mean(z, axis=2)
            z3     = z[:, :, np.newaxis]
            result = img * (1.0 - z3) + result * z3

        return np.clip(result, 0.0, 1.0).astype(np.float32)


class TintNode(BaseNode):
    """
    Tint
    ----
    Multiplies every pixel's brightness by a chosen solid color.
    Black stays black; bright areas take on the chosen hue at full
    saturation.  Use this to give each threshold layer its own color
    identity before compositing them together.

    Works on both greyscale and color inputs — on a color input it
    shifts the overall hue toward the chosen color.

    PARAMETERS:
      Color    — the tint color (RGB picker).
      Strength — 0 = original image unchanged, 1 = fully tinted.
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.color_id    = dpg.generate_uuid()
        self.strength_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Tint")
            dpg.add_color_edit(
                default_value=(255, 100, 50, 255),
                tag=self.color_id, width=150,
                no_alpha=True
            )
            dpg.add_slider_float(
                label="Strength", default_value=1.0,
                min_value=0.0, max_value=1.0,
                width=130, tag=self.strength_id
            )

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out")

    def process(self, input_image):
        if input_image is None:
            return None

        img      = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        strength = float(dpg.get_value(self.strength_id))

        raw  = dpg.get_value(self.color_id)
        tint = np.array([raw[0] / 255.0, raw[1] / 255.0, raw[2] / 255.0],
                        dtype=np.float32)

        if img.ndim == 2:
            img = np.stack([img, img, img], axis=2)
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        tinted = img * tint
        return (img * (1.0 - strength) + tinted * strength).astype(np.float32)


class ColorMaxAccumulatorNode(BaseNode):
    """
    Color Max Accumulator
    ---------------------
    Like Max Brightness Accumulator, but the full RGB color of each frame
    is kept — never converted to grayscale.

    For every pixel, the brightest R, G, and B value seen across all frames
    is held independently.  A red flash in frame 10 and a blue flash in
    frame 40 will both survive in the final composite as separate colors.

    HOW IT WORKS:
      Each incoming frame is treated as a color contribution:
        ADD FACTOR  — how strongly the new frame pushes the buffer UP.
        SUB FACTOR  — how strongly it pulls dark areas DOWN each tick.
        GAMMA       — curve applied to the final output (>1 brightens
                      midtones, <1 darkens them).

    WORKFLOW:
      1. Connect a color image source (loader, Color Apply, etc.) directly.
      2. Click "Reset" to clear the buffer.
      3. Play or run a batch — color accumulates across frames.
      4. Adjust Add/Sub/Gamma while running to tune the result live.

    DIFFERENCE FROM GRAYSCALE MAX:
      Grayscale Max converts every frame to luminance first, so all color
      is lost.  This node keeps R, G, B as three independent channels,
      so footage with varied colors produces a color painting rather than
      a white-on-black map.
    """

    _BLEND_MODES = ["Blend", "Add", "Lighten (Max)", "Screen", "Multiply"]

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.add_id      = dpg.generate_uuid()
        self.sub_id      = dpg.generate_uuid()
        self.gamma_id    = dpg.generate_uuid()
        self.bg_color_id = dpg.generate_uuid()
        self.reset_id    = dpg.generate_uuid()
        self.mode_id     = dpg.generate_uuid()
        self.info_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Color In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Max Accumulator")
            dpg.add_combo(self._BLEND_MODES, label="Mode",
                          default_value="Blend", width=130, tag=self.mode_id)
            dpg.add_text("  Blend: continuous lerp (living memory)\n"
                         "  Add/Lighten/Screen: once per unique frame\n"
                         "  Multiply: darkening stack",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_slider_float(label="Blend In",    default_value=0.4,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.add_id)
            dpg.add_slider_float(label="Chroma Gate", default_value=0.15,
                                 min_value=0.0, max_value=0.5, width=130, tag=self.sub_id)
            dpg.add_text("  ^ below = no contribution (Blend mode only)",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Gamma",        default_value=1.15,
                                 min_value=0.1, max_value=3.0, width=130, tag=self.gamma_id)
            dpg.add_text("Background Color (start):")
            dpg.add_color_edit(
                default_value=(255, 255, 255, 255),
                tag=self.bg_color_id, width=130,
                no_alpha=True
            )
            with dpg.group(horizontal=True):
                dpg.add_button(label="White BG", width=60,
                               callback=lambda: dpg.set_value(self.bg_color_id, (255, 255, 255, 255)))
                dpg.add_button(label="Black BG", width=60,
                               callback=lambda: dpg.set_value(self.bg_color_id, (0, 0, 0, 255)))
            dpg.add_button(label="Reset", callback=self._reset, tag=self.reset_id)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Out")

        self._accumulator    = None
        self._last_frame_key = None
        self._frame_count    = 0

    def _reset(self, s=None, d=None):
        self._accumulator    = None
        self._last_output    = None
        self._last_frame_key = None
        self._frame_count    = 0
        try: dpg.set_value(self.info_id, "Frames: 0")
        except: pass

    def process(self, input_image):
        if input_image is None:
            return self._accumulator
        if not BaseNode._advancing:
            return self._accumulator

        # Ensure 3-channel float — guard against 0-d or malformed arrays
        try:
            img = np.clip(input_image.astype(np.float32), 0.0, 1.0)
        except Exception:
            return self._accumulator
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.ndim != 3:
            return self._accumulator   # 0-d or 1-d — skip
        if img.shape[2] > 3:
            img = img[:, :, :3]
        if img.shape[2] < 3:
            return self._accumulator

        blend_in   = float(dpg.get_value(self.add_id))
        white_gate = float(dpg.get_value(self.sub_id))
        gamma      = float(dpg.get_value(self.gamma_id))
        mode       = dpg.get_value(self.mode_id)

        # Snapshot — _reset() can set self._accumulator to None from the main
        # thread while the pipeline thread is mid-computation.
        acc = self._accumulator
        if acc is None or acc.shape != img.shape:
            rgba = dpg.get_value(self.bg_color_id)
            bg   = np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)
            acc  = np.tile(bg, (img.shape[0], img.shape[1], 1)).astype(np.float32)
            self._accumulator    = acc
            self._last_frame_key = None
            self._frame_count    = 0

        if mode == "Blend":
            new_chroma = np.max(img, axis=2) - np.min(img, axis=2)
            acc_chroma = np.max(acc, axis=2) - np.min(acc, axis=2)
            ramp           = max(white_gate, 0.05)
            chroma_weight  = np.clip((new_chroma - white_gate) / ramp, 0.0, 1.0)
            compete_weight = np.clip(new_chroma / (acc_chroma + 0.01), 0.0, 1.0)
            weight         = chroma_weight * compete_weight
            eff            = blend_in * weight[:, :, np.newaxis]
            acc = acc * (1.0 - eff) + img * eff
            acc = np.clip(acc, 0.0, 1.0)
            self._accumulator  = acc
            self._frame_count += 1

        else:
            frame_key = hash(img.data.tobytes()[::64])
            if frame_key == self._last_frame_key:
                result = np.power(np.clip(acc, 0.0, 1.0), 1.0 / max(gamma, 0.01))
                return np.clip(result, 0.0, 1.0).astype(np.float32)
            self._last_frame_key = frame_key
            self._frame_count   += 1

            if mode == "Add":
                acc = np.clip(acc + img * blend_in, 0.0, 1.0)
            elif mode == "Lighten (Max)":
                acc = np.maximum(acc, img * blend_in)
            elif mode == "Screen":
                layer = img * blend_in
                acc   = np.clip(1.0 - (1.0 - acc) * (1.0 - layer), 0.0, 1.0)
            elif mode == "Multiply":
                acc = np.clip(acc * (1.0 - blend_in * (1.0 - img)), 0.0, 1.0)

            self._accumulator = acc

        try: dpg.set_value(self.info_id, f"Frames: {self._frame_count}")
        except: pass

        result = np.power(np.clip(acc, 0.0, 1.0), 1.0 / max(gamma, 0.01))
        return np.clip(result, 0.0, 1.0).astype(np.float32)


class ColorDecayNode(BaseNode):
    """
    Color Decay
    -----------
    Like the Decay Accumulator but works in full RGB — never converts to
    grayscale.  Each new frame blends into a fading color "memory".

    HIGH DECAY (0.95+) = long memory, slow fade, colors linger for many frames.
    LOW DECAY  (0.7)   = fast blend, only recent frames survive.

    HOW IT WORKS:
      accumulator = accumulator * decay + new_frame * (1 - decay)

    Because the blend is per-channel, if the source footage has saturated
    colors (or if you feed a color-tinted image), those tints accumulate
    and blend rather than washing out to grey.

    WORKFLOW:
      Works exactly like Decay Accumulator — connect, play, adjust Decay
      live.  Click Reset to clear the color memory and start fresh.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.decay_id  = dpg.generate_uuid()
        self.reset_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Color In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Decay")
            dpg.add_slider_float(label="Decay Factor", default_value=0.92,
                                 min_value=0.0, max_value=0.99, width=130, tag=self.decay_id)
            dpg.add_button(label="Reset", callback=self._reset)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Out")

        self._accumulator = None

    def _reset(self, s=None, d=None):
        self._accumulator = None
        self._last_output = None

    def process(self, input_image):
        if input_image is None:
            return self._accumulator
        if not BaseNode._advancing:
            return self._accumulator

        img = np.clip(input_image.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        decay = dpg.get_value(self.decay_id)

        if self._accumulator is None or self._accumulator.shape != img.shape:
            self._accumulator = img.copy()
            return self._accumulator

        self._accumulator = self._accumulator * decay + img * (1.0 - decay)
        return np.clip(self._accumulator, 0.0, 1.0).astype(np.float32)


class MaskRemapNode(BaseNode):
    """
    Mask Remap
    ----------
    A two-input gate that uses one image to control WHERE color shows
    from a second image.

    INPUT A  — the detection mask (e.g. a clean edge or threshold image).
               Bright pixels here become the "window" that lets color through.

    INPUT B  — the color source (e.g. your processed or colorized image).
               Only pixels from B that sit behind a bright spot in A are kept.

    HOW IT WORKS:
      For every pixel:
        - If A is brighter than the Threshold → output B's color at that pixel.
        - If A is darker than the Threshold  → output black (fully masked out).

    USE CASE EXAMPLE:
      You have a clean edge-detected frame (A) and a color-accumulation
      frame (B).  Connect A as the mask so only pixels that sit on a real
      edge survive — all the noise and background from B is cut away.

    THRESHOLD — how bright A needs to be for B to show through.
                Lower = more of B survives; Higher = only the brightest
                spots in A act as a gate.

    INVERT MASK — flip A before the gate so that dark areas let B through
                  instead of bright areas.  Useful for silhouette cutouts.
    """

    def __init__(self, label, pos):
        super().__init__(label, pos)

    def build_ui(self):
        self.input_a_id  = dpg.generate_uuid()
        self.input_b_id  = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.invert_id   = dpg.generate_uuid()
        self.bg_color_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_a_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("A  Mask (gate)")

        with dpg.node_attribute(tag=self.input_b_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("B  Color source")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_float(
                label="Threshold", default_value=0.1,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_checkbox(label="Invert Mask", tag=self.invert_id)
            dpg.add_text("Background Color:")
            dpg.add_color_edit(
                default_value=(0, 0, 0, 255),
                tag=self.bg_color_id, width=140,
                no_alpha=True
            )

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Remapped Out")

    def process(self, img_a, img_b):
        """Gate img_b pixels by brightness of img_a."""
        # Pass-through if bypassed
        if self.is_bypassed():
            return img_b if img_b is not None else img_a

        # Need at least one input to do anything
        if img_a is None and img_b is None:
            return None
        if img_a is None:
            return img_b
        if img_b is None:
            # Only mask present — output the mask itself
            return img_a

        thresh  = dpg.get_value(self.thresh_id)
        invert  = dpg.get_value(self.invert_id)

        # --- Normalise A to a float32 grayscale mask [0..1] ---
        a = img_a.astype(np.float32)
        if a.ndim == 3:
            a = np.mean(a[:, :, :3], axis=2)
        # Match dimensions of B
        b = img_b.astype(np.float32)
        if a.shape[:2] != b.shape[:2]:
            a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)

        gate = a >= thresh
        if invert:
            gate = ~gate

        rgba = dpg.get_value(self.bg_color_id)
        bg = np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)

        # --- Apply gate: keep B where gate is True, else background color ---
        if b.ndim == 2:
            out = np.where(gate, b, np.mean(bg))
        else:
            gate3 = gate[:, :, np.newaxis]
            out = np.where(gate3, b, bg)

        return np.clip(out, 0.0, 1.0).astype(np.float32)


class GuidedFilterNode(BaseNode):
    """
    Guided Filter — Mask Edge Refiner
    -----------------------------------
    Sharpens the edges of a rough mask (e.g. from SAM2) by snapping them
    to real object boundaries found in a full-color guide image.

    TWO INPUTS:
      Mask In   — the rough mask to be refined (e.g. SAM2 output,
                  thresholded image, or any soft edge map).
      Guide In  — the original color photo from your loader.
                  Its edges are used as a precision reference.

    HOW IT WORKS:
      The guided filter smooths the mask while preserving edges that
      exist in the guide image.  Where the color photo has a sharp
      boundary, the mask edge snaps to it.  Flat regions (like a shadow
      on a wall) get smoothed out so they don't create false edges.
      Shadow color shifts don't confuse it because the mask is already
      telling it where the object is — the guide just sharpens the line.

    PARAMETERS:
      Radius      — how far the filter looks for edges in the guide (px).
                    Larger = smoother result, smaller = tighter snap.
                    Start around 8-16.
      Epsilon     — how sharp an edge in the guide needs to be to snap to.
                    Low = snaps to fine detail. High = only snaps to strong
                    edges, ignores texture. Start around 0.01-0.05.
      Threshold   — after filtering, cutoff to binarise the result.
                    Raise to shrink the mask, lower to expand it.

    TYPICAL SETUP:
      ImageSequence (masks from ComfyUI/SAM2) → Mask In
      ImageSequence (original color frames)   → Guide In
      GuidedFilter → your accumulators / edge tools
    """

    def build_ui(self):
        self.mask_id    = dpg.generate_uuid()
        self.guide_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.expand_id  = dpg.generate_uuid()
        self.radius_id  = dpg.generate_uuid()
        self.eps_id     = dpg.generate_uuid()
        self.strength_id = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.binary_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask In (rough)")

        with dpg.node_attribute(tag=self.guide_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Guide In (color photo)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Guided Filter")
            dpg.add_separator()
            dpg.add_slider_int(
                label="Expand (px)", default_value=4,
                min_value=0, max_value=40,
                width=140, tag=self.expand_id
            )
            dpg.add_text("  ^ dilate mask before filter snaps edge", color=[120,120,120,200])
            dpg.add_slider_int(
                label="Radius", default_value=12,
                min_value=1, max_value=64,
                width=140, tag=self.radius_id
            )
            dpg.add_slider_float(
                label="Edge Softness", default_value=0.001,
                min_value=0.0001, max_value=0.2,
                width=140, tag=self.eps_id
            )
            dpg.add_text("  ^ low=sharp snap, high=smooth blur", color=[120,120,120,200])
            dpg.add_slider_float(
                label="Strength", default_value=1.0,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.strength_id
            )
            dpg.add_text("  ^ 0 = original mask, 1 = fully filtered", color=[120,120,120,200])
            dpg.add_separator()
            dpg.add_checkbox(label="Binarise output", default_value=False,
                             tag=self.binary_id)
            dpg.add_slider_float(
                label="Threshold", default_value=0.3,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_text("  ^ lower = wider mask, higher = tighter", color=[120,120,120,200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Refined Mask Out")

    def process(self, mask, guide):
        if mask is None:
            return None

        # Convert mask to float32 grayscale
        m = np.clip(mask.astype(np.float32), 0.0, 1.0)
        if m.ndim == 3:
            m = np.mean(m[:, :, :3], axis=2)

        # If no guide connected, just pass the mask through
        if guide is None:
            g = np.dstack([m, m, m])
        else:
            g = np.clip(guide.astype(np.float32), 0.0, 1.0)
            if g.ndim == 2:
                g = np.dstack([g, g, g])
            elif g.shape[2] > 3:
                g = g[:, :, :3]

        radius   = dpg.get_value(self.radius_id)
        epsilon  = dpg.get_value(self.eps_id)
        expand   = dpg.get_value(self.expand_id)
        strength = dpg.get_value(self.strength_id)

        # Resize mask to match guide if needed
        if m.shape[:2] != g.shape[:2]:
            m = cv2.resize(m, (g.shape[1], g.shape[0]),
                           interpolation=cv2.INTER_LINEAR)

        original_m = m.copy()

        # Pre-expand: dilate the mask outward so the guided filter has
        # inflated edges to snap back to real photo boundaries.
        if expand > 0:
            k = 2 * expand + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            m = cv2.dilate(m, kernel, iterations=1)

        # Apply guided filter — use box-filter approximation (no extra deps needed)
        filtered = self._guided_filter_approx(m, g, radius, epsilon)

        # Blend between original mask and filtered result
        if strength < 1.0:
            result = (1.0 - strength) * original_m + strength * filtered
        else:
            result = filtered

        # Optionally binarise
        if dpg.get_value(self.binary_id):
            thresh = dpg.get_value(self.thresh_id)
            result = (result >= thresh).astype(np.float32)

        # Return as 3-channel so it works with all downstream nodes
        result = np.clip(result, 0.0, 1.0)
        return np.dstack([result, result, result]).astype(np.float32)

    def _guided_filter_approx(self, mask, guide, r, eps):
        """Per-channel guided filter — runs once per RGB channel of the guide
        and averages the results.  This catches color edges (hue shifts,
        saturation changes) that a grayscale-only guide completely misses."""
        p     = mask.astype(np.float32)
        ksize = 2 * r + 1

        mean_p = cv2.boxFilter(p, cv2.CV_32F, (ksize, ksize))

        if guide.ndim == 3:
            channels = [guide[:, :, c].astype(np.float32)
                        for c in range(min(3, guide.shape[2]))]
        else:
            channels = [guide.astype(np.float32)]

        outputs = []
        for I in channels:
            mean_I  = cv2.boxFilter(I,     cv2.CV_32F, (ksize, ksize))
            mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (ksize, ksize))
            mean_II = cv2.boxFilter(I * I, cv2.CV_32F, (ksize, ksize))

            cov_Ip = mean_Ip - mean_I * mean_p
            var_I  = mean_II - mean_I * mean_I

            a = cov_Ip / (var_I + eps)
            b = mean_p - a * mean_I

            mean_a = cv2.boxFilter(a, cv2.CV_32F, (ksize, ksize))
            mean_b = cv2.boxFilter(b, cv2.CV_32F, (ksize, ksize))

            outputs.append(np.clip(mean_a * I + mean_b, 0.0, 1.0))

        return np.mean(outputs, axis=0).astype(np.float32)


class SelectiveFocusNode(BaseNode):
    """
    Selective Sharpen / Blur
    -------------------------
    Sharpens or blurs different areas of the SAME image based on a
    separate mask, instead of applying one blur or sharpen amount to
    the whole frame.

    TWO INPUTS:
      Image In  — the photo or processed result you want to refine
                  (e.g. the output of Color Apply or any other node).
      Mask In   — a separate grayscale mask (line tracing, edge map,
                  distance field, hand-painted mask, etc.) that decides
                  WHERE each effect applies.
                  Bright mask = sharpen.  Dark mask = blur.

    CONTROLS:
      Sharpen Amount — strength of unsharp-mask sharpening applied
                       wherever the mask is bright. 0 = no sharpening.
      Blur Amount    — gaussian blur radius (px) applied wherever the
                       mask is dark. 0 = no blur.
      Mask Softness  — blurs the mask itself so sharpen/blur regions
                       fade into each other instead of a hard cutoff.
      Invert Mask    — swap which side gets sharpened vs blurred.

    TYPICAL SETUP:
      ColorApply output ──────────────────→ Image In
      EdgeFinder / line trace output ─────→ Mask In
      SelectiveFocus → Viewer / Exporter
    """

    def build_ui(self):
        self.image_id    = dpg.generate_uuid()
        self.mask_id     = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.sharpen_id  = dpg.generate_uuid()
        self.blur_id     = dpg.generate_uuid()
        self.softness_id = dpg.generate_uuid()
        self.invert_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.image_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(tag=self.mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask In (grayscale)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Selective Sharpen / Blur")
            dpg.add_separator()
            dpg.add_slider_float(label="Sharpen Amount", default_value=1.0,
                                 min_value=0.0, max_value=3.0, width=150,
                                 tag=self.sharpen_id)
            dpg.add_slider_float(label="Blur Amount", default_value=4.0,
                                 min_value=0.0, max_value=15.0, width=150,
                                 tag=self.blur_id)
            dpg.add_slider_int(label="Mask Softness", default_value=5,
                               min_value=0, max_value=25, width=150,
                               tag=self.softness_id)
            dpg.add_checkbox(label="Invert Mask", default_value=False,
                             tag=self.invert_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out")

    def process(self, image_in, mask_in):
        if image_in is None:
            return None
        if self.is_bypassed():
            return image_in
        if mask_in is None:
            # No mask connected yet — pass the image through unchanged
            # rather than guessing at a default split.
            return image_in

        sharpen_amt = float(dpg.get_value(self.sharpen_id))
        blur_amt    = float(dpg.get_value(self.blur_id))
        softness    = int(dpg.get_value(self.softness_id))
        invert      = dpg.get_value(self.invert_id)

        img = np.clip(image_in, 0, 1).astype(np.float32)
        h, w = img.shape[:2]

        mask = mask_in.astype(np.float32)
        if mask.ndim == 3:
            mask = np.mean(mask, axis=2)
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.clip(mask, 0, 1)

        if invert:
            mask = 1.0 - mask
        if softness > 0:
            k = softness * 2 + 1   # always odd, scales with the slider
            mask = cv2.GaussianBlur(mask, (k, k), 0)

        if sharpen_amt > 0:
            low = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5)
            sharpened = np.clip(img + sharpen_amt * (img - low), 0, 1)
        else:
            sharpened = img

        if blur_amt > 0:
            blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=blur_amt)
        else:
            blurred = img

        m3 = mask[:, :, np.newaxis] if img.ndim == 3 else mask
        out = m3 * sharpened + (1.0 - m3) * blurred
        return np.clip(out, 0, 1).astype(np.float32)


class ParamAnimNode(BaseNode):
    """
    Parameter Animator
    ------------------
    Steps any slider on any node from Start to End in N steps,
    saving the current pipeline output as a frame at each step.
    Plays back as a video of your composition unfolding.

    WORKFLOW:
      1. Connect your final processing node's output to the Input pin.
      2. Type the exact label of the node you want to sweep
         (e.g. "Edge Accumulator") into Target Node.
      3. Type the exact label of the slider (e.g. "Threshold") into Parameter.
      4. Set Start, End, and Steps.
      5. Give it an Output Name and hit Record.
      6. Frames are saved to output_data/images/<name>_anim/.
      7. Hit Make Video to stitch them into an mp4 in the same folder.

    TIPS:
      - Works on any slider on any node in the current graph.
      - Check the terminal for "not found" messages if nothing happens.
      - Run your accumulator to a baked state first, then hit Record.
    """

    def build_ui(self):
        self.input_id      = dpg.generate_uuid()
        self.output_id     = dpg.generate_uuid()
        self.node_label_id = dpg.generate_uuid()
        self.param_id      = dpg.generate_uuid()
        self.start_id      = dpg.generate_uuid()
        self.end_id        = dpg.generate_uuid()
        self.steps_id      = dpg.generate_uuid()
        self.name_id       = dpg.generate_uuid()
        self.fps_id        = dpg.generate_uuid()
        self.record_id     = dpg.generate_uuid()
        self.video_id      = dpg.generate_uuid()
        self.status_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In (passthrough)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Parameter Animator")
            dpg.add_separator()
            dpg.add_input_text(label="Target Node",  default_value="", width=160, tag=self.node_label_id)
            dpg.add_input_text(label="Parameter",    default_value="", width=160, tag=self.param_id)
            dpg.add_separator()
            dpg.add_input_float(label="Start",  default_value=0.0, width=100, tag=self.start_id)
            dpg.add_input_float(label="End",    default_value=1.0, width=100, tag=self.end_id)
            dpg.add_input_int(  label="Steps",  default_value=20,  width=100, tag=self.steps_id)
            dpg.add_separator()
            dpg.add_input_text( label="Output Name", default_value="anim", width=120, tag=self.name_id)
            dpg.add_input_int(  label="FPS",         default_value=12,     width=80,  tag=self.fps_id)
            dpg.add_separator()
            dpg.add_button(label="Record",     tag=self.record_id, callback=self._do_record)
            dpg.add_button(label="Make Video", tag=self.video_id,  callback=self._make_video)
            dpg.add_text("Ready.", tag=self.status_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out (passthrough)")

        self._last_frame    = None
        self._session_getter = None   # wired by app.py like ImageExporterNode
        self._anim_folder   = None

    # ------------------------------------------------------------------

    def process(self, input_image):
        """Passthrough — just stores a reference to the current frame."""
        self._last_frame = input_image
        return input_image

    # ------------------------------------------------------------------

    def _find_widget(self, node_label, param_label):
        """Scan all nodes for one whose DPG label matches node_label,
        then scan its children for a widget labelled param_label."""
        if self._session_getter is None:
            return None, None
        nodes, _ = self._session_getter()
        target_node = None
        for n in nodes:
            if dpg.get_item_label(n.node_id) == node_label:
                target_node = n
                break
        if target_node is None:
            return None, target_node
        widget = self._scan_for_label(target_node.node_id, param_label)
        return widget, target_node

    def _scan_for_label(self, item_id, label):
        """Recursively search DPG children for a widget with the given label."""
        children = dpg.get_item_children(item_id, slot=1)
        if not children:
            return None
        for child in children:
            if dpg.get_item_label(child) == label:
                try:
                    dpg.get_value(child)  # confirm it has a readable value
                    return child
                except Exception:
                    pass
            found = self._scan_for_label(child, label)
            if found:
                return found
        return None

    # ------------------------------------------------------------------

    def _do_record(self, sender=None, data=None):
        import __main__

        node_label  = dpg.get_value(self.node_label_id).strip()
        param_label = dpg.get_value(self.param_id).strip()
        start       = float(dpg.get_value(self.start_id))
        end         = float(dpg.get_value(self.end_id))
        steps       = max(2, int(dpg.get_value(self.steps_id)))
        name        = dpg.get_value(self.name_id).strip() or "anim"

        if not node_label or not param_label:
            dpg.set_value(self.status_id, "Set Target Node + Parameter first")
            return

        widget, _ = self._find_widget(node_label, param_label)
        if widget is None:
            dpg.set_value(self.status_id, f"Not found: '{node_label}' / '{param_label}'")
            print(f"ParamAnim: could not find node='{node_label}' param='{param_label}'")
            return

        # Create output folder
        base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "images", f"{name}_anim")
        os.makedirs(folder, exist_ok=True)
        self._anim_folder = folder

        step_values = np.linspace(start, end, steps)
        for i, val in enumerate(step_values):
            dpg.set_value(self.status_id, f"Step {i+1}/{steps}  val={val:.3f}")
            dpg.set_value(widget, float(val))
            if hasattr(__main__, 'run_pipeline'):
                __main__.run_pipeline()
            dpg.render_dearpygui_frame()
            if self._last_frame is not None:
                uint8 = (np.clip(self._last_frame, 0, 1) * 255).astype(np.uint8)
                bgr   = uint8[:, :, ::-1] if uint8.ndim == 3 else uint8
                path  = os.path.join(folder, f"{name}_{i:04d}.jpg")
                cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        dpg.set_value(self.status_id, f"Done — {steps} frames → {folder}")
        print(f"ParamAnim: recorded {steps} frames to {folder}")

    # ------------------------------------------------------------------

    def _make_video(self, sender=None, data=None):
        """Compile the saved frames in the anim folder into an mp4."""
        name   = dpg.get_value(self.name_id).strip() or "anim"
        base   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "images", f"{name}_anim")

        if not os.path.isdir(folder):
            dpg.set_value(self.status_id, "No anim folder found — record first")
            return

        frames = sorted(glob_frames(folder))
        if not frames:
            dpg.set_value(self.status_id, "No frames found in folder")
            return

        fps    = max(1, int(dpg.get_value(self.fps_id)))
        first  = cv2.imread(frames[0])
        if first is None:
            dpg.set_value(self.status_id, "Could not read frames")
            return

        h, w   = first.shape[:2]
        out_path = os.path.join(folder, f"{name}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        for f in frames:
            frame = cv2.imread(f)
            if frame is not None:
                writer.write(frame)
        writer.release()

        dpg.set_value(self.status_id, f"Video saved: {name}.mp4")
        print(f"ParamAnim: video → {out_path}")


def glob_frames(folder):
    """Return all jpg/png paths in a folder, sorted."""
    import glob as _glob
    result = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        result.extend(_glob.glob(os.path.join(folder, ext)))
    return sorted(result)


class SlitScanNode(BaseNode):
    """
    Slit Scan
    ---------
    A slit-scan effect with a soft blending window.  Each frame, the scan
    head advances by Step Size pixels at full strength (the leading edge),
    and the Blend Window zone behind it is re-blended into the canvas with
    a falling-off weight — so the transition is always soft rather than a
    hard stamp.

    PARAMETERS:
      Sample Pos    — which column (or row) of the source to slice.
      Sample Width  — how many pixels to average for each sample.
                      1 = pure single-column slice.  Higher = smoother.
      Step Size     — pixels the head advances each frame.  Also defines
                      the leading edge width (always at full strength).
      Blend Window  — total pixels behind the leading edge that are
                      re-blended every frame.  Larger = softer fade-in.
      Blend Strength — how strongly the non-leading zone blends (0–1).
      Falloff       — how blend weight decays back from the leading edge.
                      Linear / Cosine / Exponential / Hard (flat window).
      Blend Mode    — how new color mixes with what is already on canvas.
                      Alpha = normal mix.  Max = keep brightest.
                      Add = accumulate (clips at white).  Screen = luminous.
      Output Size   — total canvas width (scan stops when it fills).
      Direction     — Left→Right / Right→Left / Top→Bottom / Bottom→Top.

    TIPS:
      - Low Step + large Blend Window = very soft, painterly transition.
      - Step = Window = classic hard stamp (same as original behavior).
      - Reset Canvas clears the buffer and starts fresh.
    """

    def build_ui(self):
        self.input_id      = dpg.generate_uuid()
        self.output_id     = dpg.generate_uuid()
        self.sample_x_id    = dpg.generate_uuid()
        self.strip_w_id     = dpg.generate_uuid()
        self.sample_step_id = dpg.generate_uuid()
        self.track_id       = dpg.generate_uuid()
        self.ping_pong_id   = dpg.generate_uuid()
        self.step_id        = dpg.generate_uuid()
        self.window_id     = dpg.generate_uuid()
        self.blend_id      = dpg.generate_uuid()
        self.falloff_id    = dpg.generate_uuid()
        self.blend_mode_id = dpg.generate_uuid()
        self.out_w_id      = dpg.generate_uuid()
        self.dir_id        = dpg.generate_uuid()
        self.reset_id      = dpg.generate_uuid()
        self.info_id       = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Slit Scan")
            dpg.add_separator()
            dpg.add_text("— Sample —", color=[160, 160, 160, 200])
            dpg.add_slider_int(label="Sample Pos",   tag=self.sample_x_id,
                               default_value=0,   min_value=0,   max_value=4000, width=150)
            dpg.add_slider_int(label="Sample Width", tag=self.strip_w_id,
                               default_value=4,   min_value=1,   max_value=4096, width=150)
            dpg.add_text("  ^ set to image width/height to sample\n"
                         "  the full composition each frame",
                         color=[120, 120, 120, 200])
            dpg.add_slider_int(label="Sample Step",  tag=self.sample_step_id,
                               default_value=0,   min_value=-200, max_value=200, width=150)
            dpg.add_text("  ^ small values (1–5) = gentle drift trail\n"
                         "  0 = fixed sample position\n"
                         "  (ignored when Track Write Head is on)",
                         color=[120, 120, 120, 200])
            dpg.add_checkbox(label="Track Write Head", default_value=False,
                             tag=self.track_id)
            dpg.add_text("  ^ sample follows write head position.\n"
                         "  Stationary = deposits bright.  Moving = faint.\n"
                         "  Like a scrolling accumulator tied to the scan.",
                         color=[120, 120, 120, 200])
            dpg.add_checkbox(label="Ping-Pong Step", default_value=False,
                             tag=self.ping_pong_id)
            dpg.add_text("  ^ reverses Sample Step AND scan direction\n"
                         "  at each canvas edge — eliminates seam\n"
                         "  when looping a ping-pong sequence",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_text("— Scan Head —", color=[160, 160, 160, 200])
            dpg.add_slider_int(label="Step Size",    tag=self.step_id,
                               default_value=3,   min_value=1,   max_value=100,  width=150)
            dpg.add_slider_int(label="Blend Window", tag=self.window_id,
                               default_value=30,  min_value=1,   max_value=500,  width=150)
            dpg.add_slider_float(label="Blend Strength", tag=self.blend_id,
                                 default_value=0.6, min_value=0.0, max_value=1.0, width=150)
            dpg.add_combo(["Linear", "Cosine", "Exponential", "Hard"],
                          default_value="Cosine", label="Falloff",
                          width=130, tag=self.falloff_id)
            dpg.add_combo(["Alpha", "Max", "Add", "Screen"],
                          default_value="Alpha", label="Blend Mode",
                          width=130, tag=self.blend_mode_id)
            dpg.add_separator()
            dpg.add_text("— Canvas —", color=[160, 160, 160, 200])
            dpg.add_slider_int(label="Output Size",  tag=self.out_w_id,
                               default_value=1000, min_value=100, max_value=8000, width=150)
            dpg.add_combo(["Left → Right", "Right → Left", "Top → Bottom", "Bottom → Top"],
                          default_value="Left → Right", label="Direction",
                          width=160, tag=self.dir_id)
            dpg.add_separator()
            dpg.add_button(label="Reset Canvas", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frame 0", tag=self.info_id)

        self.add_bypass_control()
        self.add_batch_reset_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Slit Scan Out")

        self._canvas      = None
        self._write_pos   = 0
        self._sample_pos  = None
        self._frame_count = 0
        self._pong        = False  # True when returning on the back leg of ping-pong

    def reset(self, sender=None, data=None):
        self._canvas      = None
        self._write_pos   = 0
        self._sample_pos  = None
        self._frame_count = 0
        self._pong        = False
        self._last_output = None
        if dpg.does_item_exist(self.info_id):
            dpg.set_value(self.info_id, "Frame 0")

    def process(self, img):
        out_sz = int(dpg.get_value(self.out_w_id))

        if img is None:
            if self._canvas is None:
                return np.zeros((720, out_sz, 3), dtype=np.float32)
            return self._canvas

        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        h, w = img.shape[:2]
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        sample_w      = max(1, int(dpg.get_value(self.strip_w_id)))
        sample_step   = int(dpg.get_value(self.sample_step_id))
        ping_pong     = dpg.get_value(self.ping_pong_id)
        step          = max(1, int(dpg.get_value(self.step_id)))
        window        = max(step, int(dpg.get_value(self.window_id)))
        blend_str     = float(dpg.get_value(self.blend_id))
        falloff       = dpg.get_value(self.falloff_id)
        blend_mode    = dpg.get_value(self.blend_mode_id)
        direction     = dpg.get_value(self.dir_id)
        vertical      = direction in ("Top → Bottom", "Bottom → Top")
        reverse       = direction in ("Right → Left", "Bottom → Top")

        # Canvas shape
        expected = (out_sz, w, 3) if vertical else (h, out_sz, 3)
        if self._canvas is None or self._canvas.shape != expected:
            self._canvas      = np.zeros(expected, dtype=np.float32)
            self._write_pos   = (out_sz - 1) if reverse else 0
            self._frame_count = 0
            self._pong        = False

        # Initialise running sample position from the UI slider on first frame
        if self._sample_pos is None:
            self._sample_pos = int(dpg.get_value(self.sample_x_id))

        if not BaseNode._advancing:
            return np.clip(self._canvas, 0.0, 1.0)

        # Sample a strip from the source, averaged to 1 unit thick.
        track = dpg.get_value(self.track_id)
        if vertical:
            src_len = h
            if track:
                # Map write head position proportionally into source coords,
                # then sample sample_w pixels behind (on the tail).
                prop = int(self._write_pos * src_len / max(out_sz, 1))
                y0   = max(0, prop - sample_w)
                y1   = min(max(y0 + 1, prop), src_len)
            else:
                y0  = max(0, min(self._sample_pos, src_len - 1))
                y1  = min(y0 + sample_w, src_len)
            sample = np.mean(img[y0:y1, :, :], axis=0, keepdims=True)  # (1, W, 3)
        else:
            src_len = w
            if track:
                prop = int(self._write_pos * src_len / max(out_sz, 1))
                x0   = max(0, prop - sample_w)
                x1   = min(max(x0 + 1, prop), src_len)
            else:
                x0  = max(0, min(self._sample_pos, src_len - 1))
                x1  = min(x0 + sample_w, src_len)
            sample = np.mean(img[:, x0:x1, :], axis=1, keepdims=True)  # (H, 1, 3)

        # Advance write head — with optional ping-pong bounce at canvas edges
        if ping_pong:
            # Current effective direction: base direction XOR pong state
            going_forward = reverse ^ self._pong  # True = moving toward low index
            if going_forward:
                new_pos = self._write_pos - step
                if new_pos < 0:
                    self._pong = not self._pong   # bounce
                    new_pos    = min(-new_pos, out_sz - 1)
                self._write_pos = max(0, new_pos)
            else:
                new_pos = self._write_pos + step
                if new_pos >= out_sz:
                    self._pong = not self._pong   # bounce
                    new_pos    = max(out_sz - 1 - (new_pos - out_sz + 1), 0)
                self._write_pos = min(out_sz - 1, new_pos)
            # Effective reverse for window/weight calc matches current leg
            eff_reverse = going_forward
            # Sample step also reverses on the pong leg
            eff_sample_step = sample_step * (-1 if self._pong else 1)
        else:
            eff_reverse     = reverse
            eff_sample_step = sample_step
            if not reverse:
                self._write_pos = min(self._write_pos + step, out_sz - 1)
            else:
                self._write_pos = max(self._write_pos - step, 0)

        # Advance sample position
        if eff_sample_step != 0:
            self._sample_pos = (self._sample_pos + eff_sample_step) % src_len

        # Window zone on canvas
        if not eff_reverse:
            zone_end   = min(self._write_pos + 1, out_sz)
            zone_start = max(0, zone_end - window)
        else:
            zone_start = max(0, self._write_pos)
            zone_end   = min(zone_start + window, out_sz)

        n = zone_end - zone_start
        if n <= 0:
            return np.clip(self._canvas, 0.0, 1.0)

        # Build per-column weight array (0=oldest edge, 1=leading edge)
        idx  = np.arange(n, dtype=np.float32)
        if not eff_reverse:
            progress = idx / max(window - 1, 1)        # 0=oldest, 1=leading
        else:
            progress = 1.0 - idx / max(window - 1, 1)  # reversed

        if falloff == "Linear":
            weights = progress
        elif falloff == "Cosine":
            weights = np.cos((1.0 - progress) * (np.pi / 2))
        elif falloff == "Exponential":
            weights = progress ** 2
        else:  # Hard — flat across the whole window
            weights = np.ones(n, dtype=np.float32)

        weights = weights * blend_str

        # Leading edge (last `step` slots): always full blend_str
        if not eff_reverse:
            lead_slice = slice(max(0, n - step), n)
        else:
            lead_slice = slice(0, min(step, n))
        weights[lead_slice] = blend_str

        weights = np.clip(weights, 0.0, 1.0)

        # Expand sample to fill zone width, then apply blend
        if vertical:
            new_color = np.repeat(sample, n, axis=0)           # (n, W, 3)
            existing  = self._canvas[zone_start:zone_end, :, :]
            w3        = weights[:, np.newaxis, np.newaxis]
        else:
            new_color = np.repeat(sample, n, axis=1)           # (H, n, 3)
            existing  = self._canvas[:, zone_start:zone_end, :]
            w3        = weights[np.newaxis, :, np.newaxis]

        if blend_mode == "Alpha":
            blended = existing * (1.0 - w3) + new_color * w3
        elif blend_mode == "Max":
            blended = np.maximum(existing, new_color * w3)
        elif blend_mode == "Add":
            blended = np.clip(existing + new_color * w3, 0.0, 1.0)
        else:  # Screen
            screened = 1.0 - (1.0 - existing) * (1.0 - new_color)
            blended  = existing * (1.0 - w3) + screened * w3

        if vertical:
            self._canvas[zone_start:zone_end, :, :] = np.clip(blended, 0.0, 1.0)
        else:
            self._canvas[:, zone_start:zone_end, :] = np.clip(blended, 0.0, 1.0)

        self._frame_count += 1
        dpg.set_value(self.info_id,
                      f"Frame {self._frame_count}  canvas={self._write_pos}  sample={self._sample_pos}")
        return np.clip(self._canvas, 0.0, 1.0)


# ===========================================================================
# EXPERIMENTAL NODES
# ===========================================================================

class FrameDiffNode(BaseNode):
    """
    Frame Difference
    ----------------
    Outputs the difference between the current frame and the previous one.
    Static areas go black; only motion shows.

    MODES:
      Absolute     — |current - previous|.  Both brighter AND darker motion
                     shows as bright output.
      Brighter     — only pixels that got brighter light up.
      Darker       — only pixels that got darker light up.
      Color Delta  — signed diff mapped to color: warm = got brighter,
                     cool = got darker, grey = no change.

    PARAMETERS:
      Threshold  — minimum change to register (filters camera noise).
      Amplify    — multiply the diff before output.  Use >1 to make
                   subtle motion visible.

    TIPS:
      - Feed into ColorMaxAccumulator to paint a history of all motion.
      - Use Brighter mode to isolate only approaching / brightening objects.
      - Reset clears the stored previous frame.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.thresh_id = dpg.generate_uuid()
        self.amp_id    = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()
        self.reset_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Frame Difference")
            dpg.add_combo(["Absolute", "Brighter", "Darker", "Color Delta"],
                          default_value="Absolute", label="Mode",
                          width=130, tag=self.mode_id)
            dpg.add_slider_float(label="Threshold", default_value=0.02,
                                 min_value=0.0, max_value=0.5, width=130, tag=self.thresh_id)
            dpg.add_slider_float(label="Amplify",   default_value=3.0,
                                 min_value=1.0, max_value=20.0, width=130, tag=self.amp_id)
            dpg.add_button(label="Reset Prev Frame", tag=self.reset_id,
                           callback=self._reset)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Diff Out")

        self._prev = None

    def _reset(self, s=None, d=None):
        self._prev = None
        self._last_output = None

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        if self._prev is None or self._prev.shape != img.shape:
            self._prev = img.copy()
            return np.zeros_like(img)

        threshold = float(dpg.get_value(self.thresh_id))
        amplify   = float(dpg.get_value(self.amp_id))
        mode      = dpg.get_value(self.mode_id)

        diff = img - self._prev   # signed, (H, W, 3)

        if mode == "Absolute":
            result = np.abs(diff)
        elif mode == "Brighter":
            result = np.maximum(diff, 0.0)
        elif mode == "Darker":
            result = np.maximum(-diff, 0.0)
        else:  # Color Delta — warm=brighter, cool=darker
            pos = np.maximum(diff, 0.0)   # (H, W, 3)
            neg = np.maximum(-diff, 0.0)
            lum_pos = np.max(pos, axis=2, keepdims=True)
            lum_neg = np.max(neg, axis=2, keepdims=True)
            warm = np.dstack([lum_pos[:, :, 0],
                              lum_pos[:, :, 0] * 0.4,
                              np.zeros(img.shape[:2], np.float32)])
            cool = np.dstack([np.zeros(img.shape[:2], np.float32),
                              lum_neg[:, :, 0] * 0.4,
                              lum_neg[:, :, 0]])
            result = warm + cool

        result = np.clip(result * amplify, 0.0, 1.0)

        # Zero out pixels below threshold
        mag = np.max(result, axis=2, keepdims=True)
        result = np.where(mag < threshold * amplify, 0.0, result)

        if BaseNode._advancing:
            self._prev = img.copy()

        return np.clip(result, 0.0, 1.0).astype(np.float32)


class PixelSortNode(BaseNode):
    """
    Pixel Sort
    ----------
    Sorts spans of pixels along rows or columns by a chosen key (brightness,
    hue, saturation, or a single channel).  Only pixels that pass a
    brightness threshold are sorted — the rest stay in place.  The result
    is the glitch-art classic: frozen-waterfall streaks that follow the
    structure of the image.

    PARAMETERS:
      Threshold   — brightness level that defines which pixels enter a sort
                    span.  Above Threshold: sorts bright spans.
                    Below Threshold: sorts dark spans.
      Sort Key    — what property determines the sort order within each span.
      Axis        — Horizontal sorts along rows; Vertical along columns.
      Reverse     — flip sort order (high → low instead of low → high).
      Mode        — Above / Below threshold determines which spans are sorted.

    TIPS:
      - Threshold ≈ 0.3 + Sort Key = Brightness + Horizontal gives classic
        streaks that flow along bright edges.
      - Combine with EdgeFinder output as a mask before this node to
        constrain sorting to edge regions only.
      - Vertical sort on a slit-scan canvas creates beautiful columnar flow.
    """

    _SEL_MODES = ["Threshold", "Bands", "Scattered"]

    def build_ui(self):
        self.input_id      = dpg.generate_uuid()
        self.output_id     = dpg.generate_uuid()
        self.thresh_id     = dpg.generate_uuid()
        self.key_id        = dpg.generate_uuid()
        self.axis_id       = dpg.generate_uuid()
        self.reverse_id    = dpg.generate_uuid()
        self.mode_id       = dpg.generate_uuid()
        self.max_span_id   = dpg.generate_uuid()
        self.chance_id     = dpg.generate_uuid()
        self.sel_mode_id   = dpg.generate_uuid()
        self.wrap_id       = dpg.generate_uuid()
        # Bands mode controls
        self.band_grp_id   = dpg.generate_uuid()
        self.band_width_id = dpg.generate_uuid()
        self.band_gap_id   = dpg.generate_uuid()
        # Threshold mode controls group
        self.thresh_grp_id = dpg.generate_uuid()
        # Scattered mode controls
        self.scat_grp_id   = dpg.generate_uuid()
        self.density_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Pixel Sort")
            dpg.add_combo(self._SEL_MODES, label="Selection",
                          default_value="Threshold", width=120,
                          tag=self.sel_mode_id, callback=self._on_sel_change)

            # --- Threshold group ---
            with dpg.group(tag=self.thresh_grp_id):
                dpg.add_slider_float(label="Threshold", default_value=0.25,
                                     min_value=0.0, max_value=1.0, width=130,
                                     tag=self.thresh_id)
                dpg.add_combo(["Above", "Below"],
                              default_value="Above", label="Mode",
                              width=80, tag=self.mode_id)
                dpg.add_text("  Above: sort bright spans\n"
                             "  Below: sort dark spans\n"
                             "  Thresh 0 + Above = whole row sorted",
                             color=[120, 120, 120, 200])

            # --- Bands group ---
            with dpg.group(tag=self.band_grp_id, show=False):
                dpg.add_slider_int(label="Band Width (px)", default_value=80,
                                   min_value=1, max_value=2000, width=130,
                                   tag=self.band_width_id)
                dpg.add_slider_int(label="Band Gap (px)", default_value=20,
                                   min_value=0, max_value=2000, width=130,
                                   tag=self.band_gap_id)
                dpg.add_text("  regular stripe pattern",
                             color=[120, 120, 120, 200])

            # --- Scattered group ---
            with dpg.group(tag=self.scat_grp_id, show=False):
                dpg.add_slider_int(label="Density %", default_value=30,
                                   min_value=1, max_value=100, width=130,
                                   tag=self.density_id)
                dpg.add_text("  random span placement per row",
                             color=[120, 120, 120, 200])

            dpg.add_separator()
            dpg.add_combo(["Brightness", "Hue", "Saturation", "Red", "Green", "Blue"],
                          default_value="Brightness", label="Sort Key",
                          width=130, tag=self.key_id)
            dpg.add_combo(["Horizontal", "Vertical"],
                          default_value="Horizontal", label="Axis",
                          width=110, tag=self.axis_id)
            dpg.add_checkbox(label="Reverse Order", tag=self.reverse_id,
                             default_value=False)
            dpg.add_checkbox(label="Wrap Edges", tag=self.wrap_id,
                             default_value=False)
            dpg.add_text("  ^ spans cross the row/column edge seamlessly",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_slider_int(label="Max Span (px)", default_value=9999,
                               min_value=1, max_value=9999, width=130,
                               tag=self.max_span_id)
            dpg.add_slider_int(label="Sort Chance %", default_value=100,
                               min_value=0, max_value=100, width=130,
                               tag=self.chance_id)
            dpg.add_text("  9999 = no cap, spans entire row/column",
                         color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Sorted Out")

    def _on_sel_change(self, sender, value):
        dpg.configure_item(self.thresh_grp_id, show=(value == "Threshold"))
        dpg.configure_item(self.band_grp_id,   show=(value == "Bands"))
        dpg.configure_item(self.scat_grp_id,   show=(value == "Scattered"))

    @staticmethod
    def _sort_spans(pixels, keys, mask, reverse, max_span, chance, rng, wrap=False):
        """Sort contiguous True spans in mask by keys, with span length cap and probability gate."""
        # Wrap: when both ends of the row/column are inside a sorted span,
        # rotate the array so the gap sits at position 0.  The split span
        # becomes contiguous, gets sorted normally, then is rotated back.
        if wrap and len(mask) > 1 and mask[0] and mask[-1]:
            gaps = np.where(~mask)[0]
            if len(gaps) > 0:
                rot    = int(gaps[0])
                pixels = np.roll(pixels, -rot, axis=0)
                keys   = np.roll(keys,   -rot)
                mask   = np.roll(mask,   -rot)
                result = PixelSortNode._sort_spans(
                    pixels, keys, mask, reverse, max_span, chance, rng, wrap=False)
                return np.roll(result, rot, axis=0)

        result = pixels.copy()
        padded = np.concatenate(([False], mask, [False]))
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends   = np.where( padded[:-1] & ~padded[1:])[0]
        for s, e in zip(starts, ends):
            pos = s
            while pos < e:
                sub_e = min(pos + max_span, e)
                if sub_e > pos and rng.random() < chance:
                    idx = np.argsort(keys[pos:sub_e])
                    if reverse:
                        idx = idx[::-1]
                    result[pos:sub_e] = pixels[pos:sub_e][idx]
                pos = sub_e
        return result

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        h, w     = img.shape[:2]
        key      = dpg.get_value(self.key_id)
        axis     = dpg.get_value(self.axis_id)
        reverse  = dpg.get_value(self.reverse_id)
        max_span = min(int(dpg.get_value(self.max_span_id)), max(h, w))
        chance   = float(dpg.get_value(self.chance_id)) / 100.0
        sel_mode = dpg.get_value(self.sel_mode_id)
        rng      = np.random.default_rng(seed=self.output_id & 0xFFFFFFFF)  # stable but unique per node

        if key == "Brightness":
            keys2d = np.mean(img, axis=2)
        elif key in ("Hue", "Saturation"):
            img8   = (img * 255).astype(np.uint8)
            hsv    = cv2.cvtColor(img8, cv2.COLOR_RGB2HSV).astype(np.float32)
            keys2d = hsv[:, :, 0] / 179.0 if key == "Hue" else hsv[:, :, 1] / 255.0
        elif key == "Red":
            keys2d = img[:, :, 0]
        elif key == "Green":
            keys2d = img[:, :, 1]
        else:
            keys2d = img[:, :, 2]

        # Build selection mask based on mode
        if sel_mode == "Threshold":
            thresh = float(dpg.get_value(self.thresh_id))
            above  = dpg.get_value(self.mode_id) == "Above"
            brightness = np.mean(img, axis=2)
            mask2d = brightness > thresh if above else brightness <= thresh

        elif sel_mode == "Bands":
            band_w = max(1, int(dpg.get_value(self.band_width_id)))
            band_g = max(0, int(dpg.get_value(self.band_gap_id)))
            period = band_w + band_g
            if axis == "Horizontal":
                # bands run along columns (stripe pattern across width)
                xs = np.arange(w)
                row_mask = (xs % period) < band_w
                mask2d   = np.tile(row_mask, (h, 1))
            else:
                ys = np.arange(h)
                col_mask = (ys % period) < band_w
                mask2d   = np.tile(col_mask[:, np.newaxis], (1, w))

        elif sel_mode == "Scattered":
            density = float(dpg.get_value(self.density_id)) / 100.0
            # Random sparse mask — gives randomly placed short spans
            mask2d = rng.random((h, w)) < density

        else:
            mask2d = np.ones((h, w), dtype=bool)

        wrap   = dpg.get_value(self.wrap_id)
        result = img.copy()
        if axis == "Horizontal":
            for y in range(h):
                result[y] = self._sort_spans(img[y], keys2d[y], mask2d[y],
                                             reverse, max_span, chance, rng, wrap)
        else:
            for x in range(w):
                result[:, x] = self._sort_spans(img[:, x], keys2d[:, x],
                                                mask2d[:, x], reverse,
                                                max_span, chance, rng, wrap)

        return result.astype(np.float32)


class GlowNode(BaseNode):
    """
    Glow / Bloom
    ------------
    Adds a soft luminous halo to bright areas without blowing out the
    image structure.  Works by extracting pixels above a threshold,
    blurring them with a large gaussian, and adding the result back on top.

    PARAMETERS:
      Threshold  — brightness level above which pixels "glow".
                   Lower = more of the image glows.  Higher = only
                   the brightest highlights glow.
      Radius     — size of the glow halo in pixels.
      Strength   — how much glow is added back to the original (0–3).
      Colorize   — when on, the glow inherits the source pixel color.
                   When off, the glow is white/luminance only.
      Blend Mode — Add: purely additive (can clip to white).
                   Screen: luminous but never clips.

    TIPS:
      - Threshold 0.6 + Radius 30 + Strength 1.2 = classic photo bloom.
      - Feed into ColorMaxAccumulator for a softly glowing accumulation.
      - Very low Threshold (0.1) creates a full-image soft-focus haze.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.thresh_id = dpg.generate_uuid()
        self.radius_id = dpg.generate_uuid()
        self.strength_id = dpg.generate_uuid()
        self.colorize_id = dpg.generate_uuid()
        self.blend_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Glow / Bloom")
            dpg.add_slider_float(label="Threshold", default_value=0.5,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.thresh_id)
            dpg.add_slider_int(label="Radius",    default_value=20,
                               min_value=1, max_value=150, width=130, tag=self.radius_id)
            dpg.add_slider_float(label="Strength", default_value=1.0,
                                 min_value=0.0, max_value=4.0, width=130, tag=self.strength_id)
            dpg.add_checkbox(label="Colorize (inherit hue)", default_value=True,
                             tag=self.colorize_id)
            dpg.add_combo(["Add", "Screen"],
                          default_value="Screen", label="Blend Mode",
                          width=90, tag=self.blend_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Glow Out")

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        thresh   = float(dpg.get_value(self.thresh_id))
        radius   = int(dpg.get_value(self.radius_id))
        strength = float(dpg.get_value(self.strength_id))
        colorize = dpg.get_value(self.colorize_id)
        blend    = dpg.get_value(self.blend_id)

        # Extract bright source: normalise so threshold maps to 0
        bright = np.clip((img - thresh) / (1.0 - thresh + 1e-6), 0.0, 1.0)

        if not colorize:
            # Luminance-only glow
            lum = np.mean(bright, axis=2, keepdims=True)
            bright = np.repeat(lum, 3, axis=2)

        # Gaussian blur the bright layer
        ksize = 2 * radius + 1
        blurred = cv2.GaussianBlur(bright, (ksize, ksize), 0)

        glow = blurred * strength

        if blend == "Add":
            result = np.clip(img + glow, 0.0, 1.0)
        else:  # Screen
            result = 1.0 - (1.0 - img) * (1.0 - glow)
            result = np.clip(result, 0.0, 1.0)

        return result.astype(np.float32)


class ColorBandingNode(BaseNode):
    """
    Color Banding (Gradient Map)
    ----------------------------
    Maps image luminance through a 5-stop color gradient.  Dark pixels get
    the first color, bright pixels get the last, with smooth interpolation
    between each stop.  Creates geological strata, thermal imaging, or
    printmaking effects.

    STOPS:
      5 color pickers — from darkest (Stop 0) to brightest (Stop 4).
      Each stop sits at an equal luminance interval (0, 0.25, 0.5, 0.75, 1).

    PRESETS (quick buttons):
      Geological — black → brown → sand → bone → white
      Thermal    — black → blue → cyan → yellow → red
      Neon       — black → purple → blue → cyan → white
      Sunset     — black → navy → violet → orange → gold

    PARAMETERS:
      Mix        — 0 = original image, 1 = full gradient map.
                   Use partial Mix to tint rather than replace.
    """

    # Preset palettes  (darkest → brightest), stored as (R,G,B) 0-255 tuples
    _PRESETS = {
        "Geological": [(10,8,6),   (80,45,20),   (160,120,70), (210,190,155), (245,240,230)],
        "Thermal":    [(0,0,0),    (0,0,180),    (0,200,200),  (230,220,0),   (220,30,10)  ],
        "Neon":       [(0,0,0),    (100,0,180),  (0,60,220),   (0,220,200),   (200,240,255)],
        "Sunset":     [(0,0,0),    (10,10,80),   (120,20,160), (220,100,30),  (255,210,60) ],
    }

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mix_id    = dpg.generate_uuid()
        self.c_ids     = [dpg.generate_uuid() for _ in range(5)]

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Banding")
            dpg.add_slider_float(label="Mix", default_value=1.0,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.mix_id)
            dpg.add_separator()
            defaults = self._PRESETS["Geological"]
            for i, cid in enumerate(self.c_ids):
                r, g, b = defaults[i]
                dpg.add_color_edit(default_value=(r, g, b, 255), tag=cid,
                                   width=130, no_alpha=True,
                                   label=f"Stop {i} ({'Dark' if i==0 else 'Bright' if i==4 else ''})")
            dpg.add_separator()
            dpg.add_text("Presets:")
            with dpg.group(horizontal=True):
                for name in self._PRESETS:
                    dpg.add_button(label=name[:4], width=38,
                                   user_data=name,
                                   callback=self._apply_preset)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Banded Out")

    def _apply_preset(self, sender, data, user_data):
        palette = self._PRESETS[user_data]
        for cid, (r, g, b) in zip(self.c_ids, palette):
            dpg.set_value(cid, (r, g, b, 255))

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        mix = float(dpg.get_value(self.mix_id))

        # Convert image to luminance
        lum = np.mean(img, axis=2)  # (H, W)

        # Build 5-stop gradient
        stops = []
        for cid in self.c_ids:
            raw = dpg.get_value(cid)
            stops.append(np.array([raw[0]/255.0, raw[1]/255.0, raw[2]/255.0], np.float32))

        positions = [0.0, 0.25, 0.5, 0.75, 1.0]
        result = np.zeros((*lum.shape, 3), dtype=np.float32)

        for i in range(len(positions) - 1):
            p0, p1 = positions[i], positions[i + 1]
            c0, c1 = stops[i], stops[i + 1]
            in_band = (lum >= p0) & (lum < p1 if i < len(positions)-2 else lum <= p1)
            if np.any(in_band):
                t = ((lum[in_band] - p0) / (p1 - p0)).reshape(-1, 1)
                result[in_band] = c0 * (1.0 - t) + c1 * t

        if mix < 1.0:
            result = img * (1.0 - mix) + result * mix

        return np.clip(result, 0.0, 1.0).astype(np.float32)


class HueBandNode(BaseNode):
    """
    Hue Band
    --------
    Extracts a mask (or masked image) for pixels whose hue falls within
    a chosen angular range on the color wheel.  Much more surgical than
    Color Mask — isolate a specific sky blue, a skin tone, a single red
    without picking individual colors by eye.

    PARAMETERS:
      Hue Center   — center of the hue band (0–360).  0/360 = red,
                     60 = yellow, 120 = green, 180 = cyan, 240 = blue,
                     300 = magenta.
      Hue Width    — angular size of the band.  30 = narrow slice,
                     120 = broad range.
      Sat Min      — ignore pixels below this saturation (greys, whites,
                     and blacks have undefined hue — this gates them out).
      Feather      — softens the band edges.  0 = hard step, 1 = full cosine
                     ramp across the whole band.
      Output Mode  — Mask: grayscale 0/1.  Masked Image: original colors
                     where selected, black elsewhere.  Inverted: everything
                     EXCEPT the hue band.

    TIPS:
      - Connect Mask output into ColorApply's Mask In to colorize only the
        selected hue region with a different source image.
      - Stack two HueBand nodes with MaskStack to select two hue ranges.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.hue_id     = dpg.generate_uuid()
        self.width_id   = dpg.generate_uuid()
        self.sat_id     = dpg.generate_uuid()
        self.feather_id = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Hue Band")
            dpg.add_slider_int(label="Hue Center", default_value=120,
                               min_value=0, max_value=360, width=130, tag=self.hue_id)
            dpg.add_text("  0=red  60=yellow  120=green\n  180=cyan 240=blue  300=magenta",
                         color=[120, 120, 120, 200])
            dpg.add_slider_int(label="Hue Width",  default_value=40,
                               min_value=1, max_value=180, width=130, tag=self.width_id)
            dpg.add_slider_float(label="Sat Min",  default_value=0.15,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.sat_id)
            dpg.add_slider_float(label="Feather",  default_value=0.3,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.feather_id)
            dpg.add_combo(["Mask", "Masked Image", "Inverted"],
                          default_value="Mask", label="Output",
                          width=120, tag=self.mode_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Hue Band Out")

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        img = np.clip(img.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        hue_center = float(dpg.get_value(self.hue_id))
        hue_width  = float(dpg.get_value(self.width_id))
        sat_min    = float(dpg.get_value(self.sat_id))
        feather    = float(dpg.get_value(self.feather_id))
        mode       = dpg.get_value(self.mode_id)

        # Convert to HSV (OpenCV hue is 0-179)
        img8 = (img * 255).astype(np.uint8)
        hsv  = cv2.cvtColor(img8, cv2.COLOR_RGB2HSV).astype(np.float32)
        h    = hsv[:, :, 0] * 2.0    # scale to 0-358
        s    = hsv[:, :, 1] / 255.0

        # Circular angular distance from center
        diff = np.abs(h - hue_center)
        diff = np.minimum(diff, 360.0 - diff)

        half_w = hue_width / 2.0
        if feather > 0.0:
            feather_px = half_w * feather
            inner      = half_w - feather_px
            mask = np.clip(1.0 - (diff - inner) / (feather_px + 1e-6), 0.0, 1.0)
        else:
            mask = (diff <= half_w).astype(np.float32)

        # Saturation gate — greys get zero weight
        sat_weight = np.clip((s - sat_min) / (0.15 + 1e-6), 0.0, 1.0)
        mask = mask * sat_weight

        if mode == "Mask":
            return mask.astype(np.float32)
        elif mode == "Masked Image":
            return (img * mask[:, :, np.newaxis]).astype(np.float32)
        else:  # Inverted
            return (1.0 - mask).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# CLAHE — Adaptive Local Contrast Enhancement
# ─────────────────────────────────────────────────────────────────────────────

class CLAHENode(BaseNode):
    """
    CLAHE — Contrast-Limited Adaptive Histogram Equalization.
    Boosts local contrast region by region without blowing out bright areas.
    Great pre-processing before edge detection or segmentation on unevenly lit
    footage.

    Luminance (LAB) — only L channel enhanced; hues stay accurate.
    Value (HSV)     — similar; slightly different tonal response.
    Grayscale       — converts first, outputs grey.

    Clip Limit — max contrast boost per tile. 1 = gentle, 20+ = aggressive.
    Tile Size  — neighbourhood size. Larger = broader, smoother correction.
    """
    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()
        self.clip_id   = dpg.generate_uuid()
        self.grid_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("CLAHE")
            dpg.add_combo(["Luminance (LAB)", "Value (HSV)", "Grayscale"],
                          default_value="Luminance (LAB)", width=160, tag=self.mode_id)
            dpg.add_slider_float(label="Clip Limit", default_value=2.0,
                                 min_value=0.5, max_value=40.0, width=150,
                                 tag=self.clip_id)
            dpg.add_slider_int(label="Tile Size", default_value=8,
                               min_value=2, max_value=32, width=150,
                               tag=self.grid_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out")

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        clip = float(dpg.get_value(self.clip_id))
        grid = int(dpg.get_value(self.grid_id))
        mode = dpg.get_value(self.mode_id)

        img_u = (np.clip(input_image, 0.0, 1.0) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))

        if mode == "Luminance (LAB)":
            lab = cv2.cvtColor(img_u, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif mode == "Value (HSV)":
            hsv = cv2.cvtColor(img_u, cv2.COLOR_RGB2HSV)
            hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
            result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        else:
            gray   = cv2.cvtColor(img_u, cv2.COLOR_RGB2GRAY)
            eq     = clahe.apply(gray)
            result = np.dstack([eq, eq, eq])

        return result.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Watershed Segmentation
# ─────────────────────────────────────────────────────────────────────────────

class WatershedNode(BaseNode):
    """
    Watershed Segmentation.
    Floods regions outward from seed points to divide the image into
    labelled regions with clear boundaries.

    Pipeline:
      1. Threshold → binary mask (Auto Thresh uses Otsu's method)
      2. Erode mask → sure foreground seeds
      3. Dilate mask → sure background limit
      4. Watershed fills the unknown zone in between
      5. Boundaries drawn where regions collide (-1 label)

    Sure FG     — fraction of distance-transform peak used as seed threshold.
                  Lower = more seeds (more segments); higher = fewer, larger.
    Dilation    — background grow distance. Higher = thinner segment borders.
    Color Seed  — change for different random region colours.
    """
    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.auto_id     = dpg.generate_uuid()
        self.thresh_grp_id = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.sure_fg_id  = dpg.generate_uuid()
        self.dilate_id   = dpg.generate_uuid()
        self.mode_id     = dpg.generate_uuid()
        self.seed_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Watershed")
            dpg.add_checkbox(label="Auto Threshold (Otsu)",
                             default_value=True, tag=self.auto_id)
            with dpg.group(tag=self.thresh_grp_id, show=False):
                dpg.add_slider_float(label="Threshold", default_value=0.5,
                                     min_value=0.0, max_value=1.0, width=150,
                                     tag=self.thresh_id)
            dpg.add_slider_float(label="Sure FG", default_value=0.5,
                                 min_value=0.05, max_value=0.95, width=150,
                                 tag=self.sure_fg_id)
            dpg.add_slider_int(label="Dilation", default_value=3,
                               min_value=1, max_value=10, width=150,
                               tag=self.dilate_id)
            dpg.add_combo(["Colored Regions", "Grayscale Regions",
                           "Boundaries Only", "Overlay on Source"],
                          default_value="Colored Regions", width=190,
                          tag=self.mode_id)
            dpg.add_slider_int(label="Color Seed", default_value=42,
                               min_value=0, max_value=999, width=150,
                               tag=self.seed_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Regions Out")

    def _on_auto_change(self):
        dpg.configure_item(self.thresh_grp_id,
                           show=not dpg.get_value(self.auto_id))

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        auto      = dpg.get_value(self.auto_id)
        thresh    = float(dpg.get_value(self.thresh_id))
        sure_frac = float(dpg.get_value(self.sure_fg_id))
        dil       = int(dpg.get_value(self.dilate_id))
        mode      = dpg.get_value(self.mode_id)
        seed      = int(dpg.get_value(self.seed_id))

        img_u = (np.clip(input_image, 0.0, 1.0) * 255).astype(np.uint8)
        gray  = cv2.cvtColor(img_u, cv2.COLOR_RGB2GRAY)

        if auto:
            _, binary = cv2.threshold(gray, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, int(thresh * 255), 255,
                                      cv2.THRESH_BINARY)

        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=dil)

        dist     = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        max_dist = dist.max()
        if max_dist < 1:
            return np.zeros_like(input_image)

        _, sure_fg = cv2.threshold(dist, sure_frac * max_dist, 255, 0)
        sure_fg    = sure_fg.astype(np.uint8)
        unknown    = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers    = markers + 1
        markers[unknown == 255] = 0

        img_bgr = cv2.cvtColor(img_u, cv2.COLOR_RGB2BGR)
        markers = cv2.watershed(img_bgr, markers)

        max_label = max(int(markers.max()), 1)

        # Fixed-size palette so region N always gets the same colour regardless
        # of how many total regions exist this frame — prevents colour cycling.
        np.random.seed(seed)
        palette    = np.random.randint(50, 230, (512, 3), dtype=np.uint8)
        palette[1] = [15, 15, 15]   # label 1 = background → near-black

        boundary_mask = (markers == -1)

        if mode == "Colored Regions":
            safe = np.clip(markers, 1, 511)
            out  = palette[safe]
            out[boundary_mask] = [255, 255, 255]

        elif mode == "Grayscale Regions":
            # Evenly-spaced gray steps; background near-black, boundaries white
            safe   = np.clip(markers, 1, max_label)
            grays  = np.linspace(20, 220, max(max_label, 1)).astype(np.uint8)
            gray_v = np.concatenate(([0], grays))   # index 0 = unused
            gray_v = np.resize(gray_v, max_label + 2)
            gmap   = gray_v[np.clip(safe, 0, len(gray_v) - 1)]
            out    = np.dstack([gmap, gmap, gmap])
            out[boundary_mask] = [255, 255, 255]

        elif mode == "Boundaries Only":
            out = np.zeros_like(img_u)
            out[boundary_mask] = [255, 255, 255]

        else:  # Overlay on Source — thick bright boundary drawn on top
            out = img_u.copy()
            # Dilate boundary by 1px so it reads clearly over any image content
            b1px   = boundary_mask.astype(np.uint8)
            thick  = cv2.dilate(b1px, np.ones((3, 3), np.uint8))
            out[thick == 1] = [255, 50, 50]

        return out.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# K-Means Color Quantize
# ─────────────────────────────────────────────────────────────────────────────

class KMeansQuantizeNode(BaseNode):
    """
    K-Means Color Quantize.
    Finds the N most representative colours in the image and replaces every
    pixel with its nearest cluster centre.

    Unlike colour banding (which maps luminance levels), K-Means clusters in
    full RGB space — it groups by what colours actually exist in the image.
    Great for segmentation: each quantized colour is a natural region.

    N Colors     — 2 = two-tone graphic, 6-8 = painterly, 12+ = photo-like.
    Quality      — Fast samples 25% of pixels for speed; Precise uses all.
                   Fast is fine for finding representative colours.
    Show Palette — draws a colour swatch strip at the bottom of the output.
    """
    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.n_id       = dpg.generate_uuid()
        self.quality_id = dpg.generate_uuid()
        self.palette_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("K-Means Quantize")
            dpg.add_slider_int(label="N Colors", default_value=6,
                               min_value=2, max_value=16, width=150,
                               tag=self.n_id)
            dpg.add_combo(["Fast", "Precise"], default_value="Fast",
                          width=100, tag=self.quality_id)
            dpg.add_checkbox(label="Show Palette Strip",
                             default_value=False, tag=self.palette_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Quantized Out")

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        n_colors = int(dpg.get_value(self.n_id))
        quality  = dpg.get_value(self.quality_id)
        show_pal = dpg.get_value(self.palette_id)

        img_u = (np.clip(input_image, 0.0, 1.0) * 255).astype(np.uint8)
        h, w  = img_u.shape[:2]

        if quality == "Fast":
            sc    = 0.25
            sh, sw = max(8, int(h * sc)), max(8, int(w * sc))
            small  = cv2.resize(img_u, (sw, sh), interpolation=cv2.INTER_AREA)
            samp   = small.reshape(-1, 3).astype(np.float32)
        else:
            samp = img_u.reshape(-1, 3).astype(np.float32)

        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, centers = cv2.kmeans(samp, n_colors, None, crit, 3,
                                   cv2.KMEANS_RANDOM_CENTERS)
        centers = centers.astype(np.float32)

        # Assign every full-res pixel to nearest centre
        pixels = img_u.reshape(-1, 3).astype(np.float32)
        diffs  = pixels[:, np.newaxis, :] - centers[np.newaxis, :, :]
        labels = np.argmin(np.sum(diffs ** 2, axis=2), axis=1)
        result = centers[labels].astype(np.uint8).reshape(h, w, 3)

        if show_pal:
            pal_h  = max(16, h // 12)
            sw_ea  = w // n_colors
            for i, c in enumerate(centers.astype(np.uint8)):
                x0 = i * sw_ea
                x1 = x0 + sw_ea if i < n_colors - 1 else w
                result[h - pal_h:h, x0:x1] = c

        return result.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# FFT Spectrum / Frequency Filter
# ─────────────────────────────────────────────────────────────────────────────

class FFTSpectrumNode(BaseNode):
    """
    FFT Spectrum and Frequency Filter.

    Spectrum  — visualises frequency content as a map. Centre = slow gradients
                (large shapes). Edges = fast changes (fine texture / noise).
                Log Scale compresses the extreme range so all detail shows.
    Low-pass  — removes high frequencies; softly blurs the image.
    High-pass — removes low frequencies; keeps only fine edges and texture.
    Band-pass — keeps only frequencies between Inner and Outer Radius.
                Creates halos, texture separation, or painterly ring effects.

    Radius %  — cutoff distance as % of image half-size.
                Low % = affects coarser structures. High % = finer detail.
    """
    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.mode_id      = dpg.generate_uuid()
        self.radius_id    = dpg.generate_uuid()
        self.outer_grp_id = dpg.generate_uuid()
        self.outer_rad_id = dpg.generate_uuid()
        self.log_id       = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("FFT Spectrum")
            dpg.add_combo(["Spectrum", "Low-pass", "High-pass", "Band-pass"],
                          default_value="Spectrum", width=130, tag=self.mode_id)
            dpg.add_slider_int(label="Radius %", default_value=15,
                               min_value=1, max_value=100, width=150,
                               tag=self.radius_id)
            with dpg.group(tag=self.outer_grp_id, show=False):
                dpg.add_slider_int(label="Outer Radius %", default_value=40,
                                   min_value=1, max_value=100, width=150,
                                   tag=self.outer_rad_id)
            dpg.add_checkbox(label="Log Scale (Spectrum)", default_value=True,
                             tag=self.log_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Output")

    def _on_mode_change(self):
        dpg.configure_item(self.outer_grp_id,
                           show=(dpg.get_value(self.mode_id) == "Band-pass"))

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        mode      = dpg.get_value(self.mode_id)
        radius_pct = int(dpg.get_value(self.radius_id))
        log_scale = dpg.get_value(self.log_id)

        img_u = (np.clip(input_image, 0.0, 1.0) * 255).astype(np.uint8)
        h, w  = img_u.shape[:2]

        half_min = min(h, w) / 2.0
        r_px     = max(1, int(radius_pct / 100.0 * half_min))

        cy, cx = h // 2, w // 2
        Y, X   = np.ogrid[:h, :w]
        dist   = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

        if mode == "Spectrum":
            gray   = cv2.cvtColor(img_u, cv2.COLOR_RGB2GRAY).astype(np.float32)
            fshift = np.fft.fftshift(np.fft.fft2(gray))
            mag    = np.abs(fshift)
            if log_scale:
                mag = np.log1p(mag)
            mx = mag.max()
            if mx > 0:
                mag = mag / mx * 255.0
            out8 = mag.astype(np.uint8)
            return np.dstack([out8, out8, out8]).astype(np.float32) / 255.0

        if mode == "Low-pass":
            mask = (dist <= r_px).astype(np.float32)
        elif mode == "High-pass":
            mask = (dist > r_px).astype(np.float32)
        else:  # Band-pass
            outer_pct = int(dpg.get_value(self.outer_rad_id))
            r_outer   = max(r_px + 1, int(outer_pct / 100.0 * half_min))
            mask = ((dist > r_px) & (dist <= r_outer)).astype(np.float32)

        # Per-channel FFT filter to preserve colour
        img_f    = img_u.astype(np.float32)
        channels = []
        for c in range(3):
            fshift = np.fft.fftshift(np.fft.fft2(img_f[:, :, c]))
            back   = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
            channels.append(back)
        result = np.stack(channels, axis=2)
        mx = result.max()
        return (np.clip(result / mx, 0.0, 1.0) if mx > 0 else result).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Tone Band (Bracket Tool)
# ─────────────────────────────────────────────────────────────────────────────

class ToneBandNode(BaseNode):
    """
    Tone Band — luminance window / bracket tool.
    Passes through only pixels whose brightness falls between Low and High.
    Everything outside that range is cut to black.

    Use multiple copies set to Darks / Mids / Highlights to split one image
    into three separate processing streams, then recombine with a blend node.

    PRESETS set Low and High for the three classic zones:
      Darks      0.00 → 0.35
      Mids       0.25 → 0.75
      Highlights 0.65 → 1.00
    (Intentional overlap so feathered edges meet without gaps.)

    MODES:
      Mask     — white where in-band, black elsewhere.  Feed into Color Apply
                 or accumulators as a control mask.
      Isolated — original pixel colours where in-band, black elsewhere.
      Preview  — shows the full image with the in-band region tinted amber.
                 Use this while tuning Low / High, then switch to your target mode.

    FEATHER — soft ramp at both band edges over this brightness width.
              0 = hard cut.  0.15 = gentle dissolve into the band.
    """

    _DARK_LO,  _DARK_HI  = 0.00, 0.35
    _MID_LO,   _MID_HI   = 0.25, 0.75
    _HIGH_LO,  _HIGH_HI  = 0.65, 1.00

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.low_id     = dpg.generate_uuid()
        self.high_id    = dpg.generate_uuid()
        self.feather_id = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Tone Band")
            with dpg.group(horizontal=True):
                dpg.add_button(label="Darks",
                               callback=lambda: self._set_band(self._DARK_LO, self._DARK_HI))
                dpg.add_button(label="Mids",
                               callback=lambda: self._set_band(self._MID_LO, self._MID_HI))
                dpg.add_button(label="Highlights",
                               callback=lambda: self._set_band(self._HIGH_LO, self._HIGH_HI))
            dpg.add_slider_float(label="Low",     default_value=0.0,
                                 min_value=0.0, max_value=1.0, width=150, tag=self.low_id)
            dpg.add_slider_float(label="High",    default_value=1.0,
                                 min_value=0.0, max_value=1.0, width=150, tag=self.high_id)
            dpg.add_slider_float(label="Feather", default_value=0.05,
                                 min_value=0.0, max_value=0.5, width=150, tag=self.feather_id)
            dpg.add_combo(["Isolated", "Mask", "Preview"],
                          default_value="Isolated", width=110, tag=self.mode_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Band Out")

    def _set_band(self, lo, hi):
        dpg.set_value(self.low_id,  lo)
        dpg.set_value(self.high_id, hi)

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        img     = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        low     = float(dpg.get_value(self.low_id))
        high    = float(dpg.get_value(self.high_id))
        feather = float(dpg.get_value(self.feather_id))
        mode    = dpg.get_value(self.mode_id)

        low, high = min(low, high), max(low, high)

        lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]

        f = max(feather, 1e-6)
        low_ramp  = np.clip((lum - low)  / f, 0.0, 1.0)
        high_ramp = np.clip((high - lum) / f, 0.0, 1.0)
        mask      = low_ramp * high_ramp

        if mode == "Mask":
            return np.dstack([mask, mask, mask])
        elif mode == "Isolated":
            return img * mask[:, :, np.newaxis]
        else:  # Preview — amber tint on the in-band region
            amber  = np.array([1.0, 0.65, 0.0], dtype=np.float32)
            w3     = mask[:, :, np.newaxis]
            return np.clip(img * (1.0 - w3 * 0.6) + amber * w3 * 0.6, 0.0, 1.0)


# =============================================================================
# BEHAVIOR ENGINES
# =============================================================================

class CellularAutomatonNode(BaseNode):
    """
    Cellular Automaton
    ------------------
    Evolves a grid of binary cells using neighbour-count rules (B/S notation).
    The grid persists between pipeline runs so the simulation advances each frame.

    BIRTH COUNTS  — digits in the "Birth" field. A dead cell comes alive when
                    it has exactly that many live neighbours. "3" = only 3.
    SURVIVE COUNTS — digits in the "Survive" field. A live cell stays alive when
                    it has exactly that many live neighbours. "23" = 2 or 3.

    PRESETS:
      Life       B3/S23     classic Conway — stable, oscillating, gliders
      High Life  B36/S23    replicators; explosive growth from small seeds
      Day&Night  B3678/S34678  symmetric; dense and sparse regions both stable
      Anneal     B4678/S35678  smoothing; noise is erased, blobs are kept
      Seeds      B2/S       no survival — pure explosive birth, feast/famine
      Coral      B3/S45678  cells grow but never die once they touch 4+

    INIT MODE — what happens on first frame or after Reset:
      From Input   threshold the incoming image to create the starting grid
      Noise        random 50/50 state
      Center Blob  small filled square in the centre of the frame
      Checkerboard alternating on/off cells

    OUTPUT MODES:
      Binary       white=alive, black=dead
      Trails       ghost of past states fades over time (Trail Decay controls rate)
      Mask on Input multiplies the live-cell mask onto the source image
    """

    _PRESETS = {
        "Life":      ("3",    "23"),
        "High Life": ("36",   "23"),
        "Day & Night": ("3678", "34678"),
        "Anneal":    ("4678", "35678"),
        "Seeds":     ("2",    ""),
        "Coral":     ("3",    "45678"),
    }

    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.preset_id    = dpg.generate_uuid()
        self.birth_id     = dpg.generate_uuid()
        self.survive_id   = dpg.generate_uuid()
        self.init_id      = dpg.generate_uuid()
        self.thresh_id    = dpg.generate_uuid()
        self.cell_size_id = dpg.generate_uuid()
        self.influence_id = dpg.generate_uuid()
        self.iters_id     = dpg.generate_uuid()
        self.decay_id     = dpg.generate_uuid()
        self.wrap_id      = dpg.generate_uuid()
        self.out_mode_id  = dpg.generate_uuid()
        self.reset_btn_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id,
                                attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In (seed)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Cellular Automaton")

            dpg.add_combo(list(self._PRESETS.keys()),
                          default_value="Life", label="Preset",
                          width=130, tag=self.preset_id)

            dpg.add_separator()
            dpg.add_input_text(label="Birth counts",   default_value="3",
                               width=100, tag=self.birth_id)
            dpg.add_input_text(label="Survive counts", default_value="23",
                               width=100, tag=self.survive_id)

            dpg.add_separator()
            dpg.add_combo(["From Input", "Continuous Blend", "Noise",
                           "Center Blob", "Checkerboard"],
                          default_value="From Input", label="Init mode",
                          width=130, tag=self.init_id)
            dpg.add_slider_float(label="Seed Density", default_value=0.35,
                                 min_value=0.0, max_value=1.0, width=150,
                                 tag=self.thresh_id)
            dpg.add_slider_int(label="Cell Size (px)", default_value=4,
                               min_value=1, max_value=32, width=150,
                               tag=self.cell_size_id)
            dpg.add_slider_float(label="Image Drive", default_value=0.3,
                                 min_value=0.0, max_value=1.0, width=150,
                                 tag=self.influence_id)
            dpg.add_slider_int(label="Iterations", default_value=3,
                               min_value=1, max_value=20, width=150,
                               tag=self.iters_id)
            dpg.add_slider_float(label="Trail Decay", default_value=0.0,
                                 min_value=0.0, max_value=0.95, width=150,
                                 tag=self.decay_id)
            dpg.add_checkbox(label="Wrap edges", default_value=True,
                             tag=self.wrap_id)
            dpg.add_combo(["Binary", "Trails", "Mask on Input"],
                          default_value="Binary", label="Output",
                          width=130, tag=self.out_mode_id)
            dpg.add_button(label="Reset State", width=90,
                           tag=self.reset_btn_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id,
                                attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("State Out")

    def _apply_preset(self):
        name = dpg.get_value(self.preset_id)
        if name in self._PRESETS:
            b, s = self._PRESETS[name]
            dpg.set_value(self.birth_id, b)
            dpg.set_value(self.survive_id, s)

    def _reset_state(self):
        self._state = None
        self._trail = None

    def reset(self):
        self._reset_state()

    @staticmethod
    def _parse_counts(s):
        return set(int(c) for c in str(s) if c.isdigit())

    @staticmethod
    def _ca_step(grid, birth, survive, wrap):
        kernel = np.array([[1, 1, 1],
                           [1, 0, 1],
                           [1, 1, 1]], dtype=np.float32)
        g = grid.astype(np.float32)
        if wrap:
            # BORDER_WRAP unsupported by filter2D in OpenCV 4.10+; pad manually
            g = np.pad(g, 1, mode='wrap')
            neighbors = cv2.filter2D(g, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            neighbors = neighbors[1:-1, 1:-1]
        else:
            neighbors = cv2.filter2D(g, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        n = np.round(neighbors).astype(np.int32)
        born         = (grid == 0) & np.isin(n, list(birth))
        survive_mask = (grid == 1) & np.isin(n, list(survive))
        return (born | survive_mask).astype(np.uint8)

    def process(self, input_image):
        if not hasattr(self, '_state'):
            self._state = None
            self._trail = None

        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        _cs = dpg.get_value(self.cell_size_id)
        if _cs is None:
            return input_image
        init_mode  = dpg.get_value(self.init_id)    or "From Input"
        thresh     = float(dpg.get_value(self.thresh_id)    or 0.35)
        cell_size  = max(1, int(_cs))
        influence  = float(dpg.get_value(self.influence_id) or 0.3)
        iters      = int(dpg.get_value(self.iters_id)       or 3)
        decay      = float(dpg.get_value(self.decay_id)     or 0.0)
        wrap       = dpg.get_value(self.wrap_id)
        out_mode   = dpg.get_value(self.out_mode_id) or "Binary"
        birth      = self._parse_counts(dpg.get_value(self.birth_id)    or "3")
        survive    = self._parse_counts(dpg.get_value(self.survive_id)  or "23")

        img = np.clip(input_image, 0, 1).astype(np.float32)
        h, w = img.shape[:2]

        # Downscale to CA grid resolution — each pixel becomes one cell block
        sh = max(1, h // cell_size)
        sw = max(1, w // cell_size)

        lum_full = np.mean(img, axis=2) if img.ndim == 3 else img.copy()
        lum = cv2.resize(lum_full, (sw, sh), interpolation=cv2.INTER_AREA)

        if self._state is None or self._state.shape != (sh, sw):
            if init_mode in ("From Input", "Continuous Blend"):
                # Probabilistic seed — brighter pixels more likely to start alive.
                # Hard threshold would make dense grids that collapse in one step.
                self._state = (np.random.random((sh, sw)) < (lum * thresh)).astype(np.uint8)
            elif init_mode == "Noise":
                self._state = np.random.randint(0, 2, (sh, sw), dtype=np.uint8)
            elif init_mode == "Center Blob":
                self._state = np.zeros((sh, sw), dtype=np.uint8)
                r = min(sh, sw) // 8
                cy, cx = sh // 2, sw // 2
                self._state[cy - r:cy + r, cx - r:cx + r] = 1
            else:  # Checkerboard
                yy, xx = np.mgrid[0:sh, 0:sw]
                self._state = ((yy + xx) % 2).astype(np.uint8)
            self._trail = self._state.astype(np.float32)
        elif init_mode == "Continuous Blend":
            # Each frame: bright areas in the image inject new alive cells.
            # This is the "image provides variable conditions" mode.
            injected = (np.random.random((sh, sw)) < (lum * thresh * 0.15)).astype(np.uint8)
            self._state = np.clip(self._state + injected, 0, 1).astype(np.uint8)

        # Image Drive — applied every frame regardless of init mode.
        # Bright areas birth new cells; dark areas kill existing cells.
        # This prevents the CA from stabilising and keeps image structure visible.
        if influence > 0.0:
            born_drive  = np.random.random((sh, sw)) < (lum * influence * 0.4)
            death_drive = np.random.random((sh, sw)) < ((1.0 - lum) * influence * 0.2)
            self._state = np.clip(self._state + born_drive.astype(np.uint8), 0, 1)
            self._state = (self._state & ~death_drive).astype(np.uint8)

        if self._trail is None:
            self._trail = self._state.astype(np.float32)
        for _ in range(iters):
            self._state = self._ca_step(self._state, birth, survive, wrap)
            if decay > 0:
                self._trail = (self._trail * decay
                               + self._state.astype(np.float32) * (1.0 - decay))

        if out_mode == "Binary":
            v = self._state.astype(np.float32)
        elif out_mode == "Trails":
            v = np.clip(self._trail if self._trail is not None
                        else self._state.astype(np.float32), 0, 1)
        else:  # Mask on Input
            m = self._state.astype(np.float32)
            # Scale mask back up to full image size (blocky nearest-neighbor)
            m_up = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            return (img * m_up[:, :, np.newaxis]).astype(np.float32)

        # Scale CA output back up to full image size (blocky nearest-neighbor)
        v_up = cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)
        return np.dstack([v_up, v_up, v_up]).astype(np.float32)


class ReactionDiffusionNode(BaseNode):
    """
    Reaction-Diffusion  (Gray-Scott model)
    ----------------------------------------
    Simulates two virtual chemicals reacting across a grid:
      U  — the resource (food).  Replenished from outside at rate F.
      V  — the activator (eater).  Removed at rate F+k.

    V consumes U (U*V²), multiplies, depletes the local resource, then
    collapses — the spatial feast/famine cycle. Different F/k values produce
    qualitatively different pattern families.

    PRESETS (F / k):
      Spots   0.037 / 0.060  — scattered blobs (mitosis at long run)
      Stripes 0.060 / 0.062  — parallel bands
      Coral   0.039 / 0.058  — branching coral structures
      Worms   0.052 / 0.065  — writhing tube network
      Chaos   0.026 / 0.051  — unpredictable feast/famine waves
      Mitosis 0.028 / 0.062  — cells that slowly divide and multiply

    F   — feed rate.  How fast U is replenished.  Low = starvation regime.
    k   — kill rate.  How fast V is removed.      Low = V dominates.
    Du  — diffusion rate of U (resource spreads quickly; default 0.16).
    Dv  — diffusion rate of V (activator spreads slowly; default 0.08).
    Steps/frame — simulation steps per pipeline run; higher = faster evolution.
    Scale — run at fraction of full resolution for speed (0.5 recommended).
    Seed from Input — use bright areas of the input image to place initial V seeds.

    OUTPUT:
      Species V   — the activator (usually the interesting channel)
      Species U   — the resource (inverse of V patterns)
      U - V diff  — difference; highlights reaction fronts
      V as Heat   — false-colour: black→blue→red→yellow→white
    """

    _PRESETS = {
        "Spots":   (0.037, 0.060),
        "Stripes": (0.060, 0.062),
        "Coral":   (0.039, 0.058),
        "Worms":   (0.052, 0.065),
        "Chaos":   (0.026, 0.051),
        "Mitosis": (0.028, 0.062),
    }

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.preset_id   = dpg.generate_uuid()
        self.f_id        = dpg.generate_uuid()
        self.k_id        = dpg.generate_uuid()
        self.du_id       = dpg.generate_uuid()
        self.dv_id       = dpg.generate_uuid()
        self.steps_id    = dpg.generate_uuid()
        self.scale_id    = dpg.generate_uuid()
        self.seed_id     = dpg.generate_uuid()
        self.out_id      = dpg.generate_uuid()
        self.reset_btn_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id,
                                attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In (seed)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Reaction-Diffusion")

            dpg.add_combo(list(self._PRESETS.keys()),
                          default_value="Chaos", label="Preset",
                          width=130, tag=self.preset_id)

            dpg.add_separator()
            dpg.add_slider_float(label="F (feed)",  default_value=0.026,
                                 min_value=0.008, max_value=0.10, width=150,
                                 tag=self.f_id, format="%.4f")
            dpg.add_slider_float(label="k (kill)",  default_value=0.051,
                                 min_value=0.03, max_value=0.08, width=150,
                                 tag=self.k_id, format="%.4f")
            dpg.add_slider_float(label="Du",        default_value=0.16,
                                 min_value=0.05, max_value=0.30, width=150,
                                 tag=self.du_id, format="%.3f")
            dpg.add_slider_float(label="Dv",        default_value=0.08,
                                 min_value=0.01, max_value=0.15, width=150,
                                 tag=self.dv_id, format="%.3f")

            dpg.add_separator()
            dpg.add_slider_int(label="Steps/frame", default_value=5,
                               min_value=1, max_value=30, width=150,
                               tag=self.steps_id)
            dpg.add_slider_float(label="Scale",     default_value=0.5,
                                 min_value=0.1, max_value=1.0, width=150,
                                 tag=self.scale_id)
            dpg.add_checkbox(label="Seed from Input", default_value=True,
                             tag=self.seed_id)
            dpg.add_combo(["Species V", "Species U", "U - V", "V as Heat"],
                          default_value="Species V", label="Output",
                          width=130, tag=self.out_id)
            dpg.add_button(label="Reset State", width=90,
                           tag=self.reset_btn_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id,
                                attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Pattern Out")

    def _apply_preset(self):
        name = dpg.get_value(self.preset_id)
        if name in self._PRESETS:
            f, k = self._PRESETS[name]
            dpg.set_value(self.f_id, f)
            dpg.set_value(self.k_id, k)

    def _reset_state(self):
        self._U = None
        self._V = None
        self._last_shape = None

    def reset(self):
        self._reset_state()

    def _init_state(self, h, w, lum=None, seed_from_input=True):
        rng = np.random.default_rng(seed=42)
        self._U = np.ones((h, w), dtype=np.float32)
        self._V = np.zeros((h, w), dtype=np.float32)

        if seed_from_input and lum is not None:
            # Bright areas in the image seed V (the activator).
            # Use lum probabilistically — a dark image would otherwise seed no V at all.
            v_from_lum = np.clip((lum - 0.3) * 1.5, 0.0, 1.0).astype(np.float32) * 0.5
            random_spots = rng.random((h, w)) > 0.97
            self._V = v_from_lum
            self._V[random_spots] = 0.5   # always scatter a few extra seeds
            self._U = np.clip(1.0 - self._V * 0.5, 0, 1)
        else:
            # Scatter random seeds
            spots = rng.random((h, w)) > 0.99
            self._V[spots] = 0.5
        # Small V noise ensures spatial gradients exist to drive pattern formation
        v_noise = rng.uniform(0.0, 0.015, (h, w)).astype(np.float32)
        u_noise = rng.uniform(-0.01, 0.01, (h, w)).astype(np.float32)
        self._U = np.clip(self._U + u_noise, 0, 1)
        self._V = np.clip(self._V + v_noise, 0, 1)
        self._last_shape = (h, w)

    # Laplacian with equal corner weighting (standard Gray-Scott discretisation)
    _LAP_KERNEL = np.array([[0.05, 0.20, 0.05],
                             [0.20, -1.0, 0.20],
                             [0.05, 0.20, 0.05]], dtype=np.float32)

    def _rd_step(self, F, k, Du, Dv):
        # BORDER_WRAP unsupported by filter2D in OpenCV 4.10+; pad manually
        U_pad = np.pad(self._U, 1, mode='wrap')
        V_pad = np.pad(self._V, 1, mode='wrap')
        Lu = cv2.filter2D(U_pad, -1, self._LAP_KERNEL,
                          borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1]
        Lv = cv2.filter2D(V_pad, -1, self._LAP_KERNEL,
                          borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1]
        uvv = self._U * self._V * self._V
        self._U += Du * Lu - uvv + F * (1.0 - self._U)
        self._V += Dv * Lv + uvv - (F + k) * self._V
        np.clip(self._U, 0, 1, out=self._U)
        np.clip(self._V, 0, 1, out=self._V)

    def process(self, input_image):
        if not hasattr(self, '_U'):
            self._U = None
            self._V = None
            self._last_shape = None

        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        # dpg.get_value() returns None if the widget isn't registered yet
        # (can happen for one frame during node creation / session reload) —
        # fall back to the preset defaults rather than crash on float(None).
        def _gv(tag, default):
            v = dpg.get_value(tag)
            return default if v is None else v

        F      = float(_gv(self.f_id, 0.026))
        k      = float(_gv(self.k_id, 0.051))
        Du     = float(_gv(self.du_id, 0.16))
        Dv     = float(_gv(self.dv_id, 0.08))
        steps  = int(_gv(self.steps_id, 5))
        scale  = float(_gv(self.scale_id, 0.5))
        seed   = _gv(self.seed_id, True)
        out_ch = _gv(self.out_id, "Species V")

        img      = np.clip(input_image, 0, 1).astype(np.float32)
        orig_h, orig_w = img.shape[:2]

        sh = max(64, int(orig_h * scale))
        sw = max(64, int(orig_w * scale))

        if self._U is None or self._last_shape != (sh, sw):
            if scale < 1.0:
                small = cv2.resize(img, (sw, sh),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = img
            lum = np.mean(small, axis=2) if small.ndim == 3 else small.copy()
            self._init_state(sh, sw, lum if seed else None,
                             seed_from_input=seed)

        for _ in range(steps):
            self._rd_step(F, k, Du, Dv)

        if out_ch == "Species V":
            raw = self._V.copy()
        elif out_ch == "Species U":
            raw = self._U.copy()
        elif out_ch == "U - V":
            raw = np.clip(self._U - self._V, 0, 1)
        else:  # V as Heat — false colour
            v   = self._V
            r   = np.clip(v * 2.0,       0, 1)
            g   = np.clip(v * 2.0 - 0.5, 0, 1)
            b   = np.clip(1.0 - v * 3.0, 0, 1)
            raw_rgb = np.dstack([r, g, b]).astype(np.float32)
            if scale < 1.0:
                raw_rgb = cv2.resize(raw_rgb, (orig_w, orig_h),
                                     interpolation=cv2.INTER_LINEAR)
            return raw_rgb

        out = cv2.resize(raw, (orig_w, orig_h),
                         interpolation=cv2.INTER_LINEAR) if scale < 1.0 else raw
        return np.dstack([out, out, out]).astype(np.float32)


class RegionApplyNode(BaseNode):
    """
    Region Apply (Masked Composite)
    --------------------------------
    Composites any two images together using a mask to control WHERE the
    effect shows through.  Wire your original image to BASE, your processed
    version (pixel sort, CA, erosion, blur — anything) to EFFECT, and your
    selection mask to MASK.

    HOW IT WORKS:
      output = Base * (1 - alpha) + Effect * alpha
      where alpha = mask * Opacity, optionally edge-softened.

    This is a universal "apply to region" node — it makes every other
    node localizable without adding mask inputs to each one individually.

    PARAMETERS:
      Opacity    — how strongly the effect shows (0 = no effect, 1 = full).
      Softness   — Gaussian blur applied to the mask before blending.
                   Smooths hard selection edges into a natural fade.
      Invert Mask — swap which region gets the effect.

    TIPS:
      - ColorMask → DistanceField → Blur → Mask In: applies effect to a
        colour-selected region with a soft falloff into the surroundings.
      - Set Opacity < 1 to mix the effect subtly rather than fully replacing.
    """

    def build_ui(self):
        self.base_id     = dpg.generate_uuid()
        self.effect_id   = dpg.generate_uuid()
        self.mask_id     = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.opacity_id  = dpg.generate_uuid()
        self.softness_id = dpg.generate_uuid()
        self.invert_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.base_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Base Image")

        with dpg.node_attribute(tag=self.effect_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Effect Image")

        with dpg.node_attribute(tag=self.mask_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask (where to apply)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Region Apply")
            dpg.add_slider_float(label="Opacity", default_value=1.0,
                                 min_value=0.0, max_value=1.0, width=130,
                                 tag=self.opacity_id)
            dpg.add_slider_int(label="Mask Softness (px)", default_value=0,
                               min_value=0, max_value=60, width=130,
                               tag=self.softness_id)
            dpg.add_text("  blurs the mask edge for natural fade",
                         color=[120, 120, 120, 200])
            dpg.add_checkbox(label="Invert Mask", default_value=False,
                             tag=self.invert_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

    def process(self, base, effect, mask):
        if base is None and effect is None:
            return None
        if base is None:
            return effect
        if effect is None:
            return base
        if self.is_bypassed():
            return base

        def to3(img):
            img = np.clip(img.astype(np.float32), 0.0, 1.0)
            if img.ndim == 2:
                img = np.dstack([img, img, img])
            elif img.shape[2] > 3:
                img = img[:, :, :3]
            return img

        b = to3(base)
        e = to3(effect)
        h, w = b.shape[:2]

        # Resize effect to match base if needed
        if e.shape[:2] != (h, w):
            e = cv2.resize(e, (w, h), interpolation=cv2.INTER_LINEAR)
            e = np.clip(e, 0.0, 1.0)
            if e.ndim == 2:
                e = np.dstack([e, e, e])

        # Build alpha from mask (or full white if no mask connected)
        if mask is not None:
            m = mask.astype(np.float32)
            if m.ndim == 3:
                m = np.mean(m[:, :, :3], axis=2)
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            m = np.clip(m, 0.0, 1.0)
        else:
            m = np.ones((h, w), dtype=np.float32)

        # Optional mask blur for soft edges
        softness = int(dpg.get_value(self.softness_id))
        if softness > 0:
            k = softness * 2 + 1
            m = cv2.GaussianBlur(m, (k, k), 0)

        if dpg.get_value(self.invert_id):
            m = 1.0 - m

        opacity = float(dpg.get_value(self.opacity_id))
        alpha   = (m * opacity)[:, :, np.newaxis]

        out = b * (1.0 - alpha) + e * alpha
        return np.clip(out, 0.0, 1.0).astype(np.float32)


class ABCompareNode(BaseNode):
    """
    A/B Image Compare
    -----------------
    Takes two image inputs and lets you compare them side by side or blend
    between them.  Wire your 'before' image to A and your 'after' (adjusted)
    image to B.

    MODES:
      Split      — image is divided at the Split Position line.
                   Left/Top = A, Right/Bottom = B.  Drag Split Position to
                   sweep the divider across the frame.
      Blend      — smooth cross-fade between A and B using the Mix slider.
                   0% = all A, 100% = all B.
      Difference — |A - B|, showing exactly what changed between the two.
                   Amplify boosts subtle differences so they're visible.
                   Pure black = identical pixels; any colour = change.

    TIPS:
      - Wire the raw loader to A and a processed version to B, then use
        Split to sweep through the frame comparing before/after.
      - Difference + Amplify 5-10 is useful for finding where an effect
        is actually doing something vs leaving pixels untouched.
    """

    def build_ui(self):
        self.image_a_id   = dpg.generate_uuid()
        self.image_b_id   = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.mode_id        = dpg.generate_uuid()
        self.axis_id        = dpg.generate_uuid()
        self.split_grp_id   = dpg.generate_uuid()
        self.split_pos_id   = dpg.generate_uuid()
        self.mix_id         = dpg.generate_uuid()
        self.amplify_id     = dpg.generate_uuid()
        self.line_id        = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.image_a_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image A (before)")

        with dpg.node_attribute(tag=self.image_b_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image B (after)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("A/B Compare")
            dpg.add_combo(["Split", "Blend", "Difference"],
                          label="Mode", default_value="Split",
                          width=120, tag=self.mode_id,
                          callback=self._on_mode_change)
            dpg.add_separator()

            # Split controls
            with dpg.group(tag=self.split_grp_id):
                dpg.add_slider_int(label="Split Position %", default_value=50,
                                   min_value=0, max_value=100, width=140,
                                   tag=self.split_pos_id)
                dpg.add_combo(["Vertical Split", "Horizontal Split"],
                              label="Axis", default_value="Vertical Split",
                              width=140, tag=self.axis_id)
                dpg.add_checkbox(label="Show divider line",
                                 default_value=True, tag=self.line_id)

            # Blend controls (hidden by default)
            dpg.add_slider_int(label="Mix % (0=A  100=B)", default_value=50,
                               min_value=0, max_value=100, width=140,
                               tag=self.mix_id, show=False)

            # Difference amplify (hidden by default)
            dpg.add_slider_float(label="Amplify", default_value=3.0,
                                 min_value=1.0, max_value=20.0, width=140,
                                 tag=self.amplify_id, show=False)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Compare Out")

    def _on_mode_change(self, sender=None, value=None):
        mode = value or dpg.get_value(self.mode_id)
        dpg.configure_item(self.split_grp_id, show=(mode == "Split"))
        dpg.configure_item(self.mix_id,       show=(mode == "Blend"))
        dpg.configure_item(self.amplify_id,   show=(mode == "Difference"))

    def process(self, image_a, image_b):
        if image_a is None:
            return image_b
        if image_b is None:
            return image_a
        if self.is_bypassed():
            return image_a

        def to3(img):
            img = np.clip(img.astype(np.float32), 0.0, 1.0)
            if img.ndim == 2:
                img = np.dstack([img, img, img])
            elif img.shape[2] > 3:
                img = img[:, :, :3]
            return img

        a = to3(image_a)
        b = to3(image_b)

        # Resize B to match A if shapes differ
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
            b = np.clip(b, 0.0, 1.0)
            if b.ndim == 2:
                b = np.dstack([b, b, b])

        h, w = a.shape[:2]
        mode = dpg.get_value(self.mode_id)

        if mode == "Split":
            pos  = int(dpg.get_value(self.split_pos_id))
            axis = dpg.get_value(self.axis_id)
            show_line = dpg.get_value(self.line_id)
            result = np.empty_like(a)
            if axis == "Vertical Split":
                x = max(0, min(w - 1, int(w * pos / 100.0)))
                result[:, :x]  = a[:, :x]
                result[:, x:]  = b[:, x:]
                if show_line and 0 < x < w:
                    result[:, x] = 1.0
            else:
                y = max(0, min(h - 1, int(h * pos / 100.0)))
                result[:y, :]  = a[:y, :]
                result[y:, :]  = b[y:, :]
                if show_line and 0 < y < h:
                    result[y, :] = 1.0

        elif mode == "Blend":
            mix    = float(dpg.get_value(self.mix_id)) / 100.0
            result = a * (1.0 - mix) + b * mix

        elif mode == "Difference":
            amp    = float(dpg.get_value(self.amplify_id))
            result = np.clip(np.abs(a - b) * amp, 0.0, 1.0)

        else:
            result = a

        return result.astype(np.float32)


class MaskLogicNode(BaseNode):
    """
    Mask Logic (Boolean Operations)
    --------------------------------
    Applies pixel-level boolean logic to one or two images. Pixels
    above the Threshold are treated as TRUE (white); pixels below
    are treated as FALSE (black). The result is always a clean
    binary black-and-white mask.

    OPERATIONS:
      AND  — white only where BOTH A and B are true
      OR   — white where A or B (or both) are true
      NOT  — invert A (true becomes false, false becomes true)
      XOR  — white where A and B differ (exactly one is true)
      NAND — opposite of AND: white everywhere except where both true
      NOR  — opposite of OR: white only where both are false

    INPUTS:
      Input A — required for all operations
      Input B — needed for AND / OR / XOR / NAND / NOR; ignored for NOT

    OUTPUT:
      Binary mask: white (1.0) = true, black (0.0) = false

    PARAMETERS:
      Mode      — which boolean operation to apply
      Threshold — brightness cutoff for "true". 0.5 means pixels
                  brighter than 50% grey are treated as true.
    """

    def build_ui(self):
        self.input_a_id   = dpg.generate_uuid()
        self.input_b_id   = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.mode_id      = dpg.generate_uuid()
        self.threshold_id = dpg.generate_uuid()

        self._last_output = None

        # INPUT A
        with dpg.node_attribute(tag=self.input_a_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Input A")

        # INPUT B
        with dpg.node_attribute(tag=self.input_b_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Input B  (not needed for NOT)")

        # CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Boolean Mask Logic")
            dpg.add_separator()
            dpg.add_combo(
                label="Mode",
                tag=self.mode_id,
                items=["AND", "OR", "NOT", "XOR", "NAND", "NOR"],
                default_value="AND",
                width=130,
            )
            dpg.add_slider_float(
                label="Threshold",
                tag=self.threshold_id,
                default_value=0.5,
                min_value=0.0,
                max_value=1.0,
                width=130,
            )

        self.add_bypass_control()

        # OUTPUT
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Result")

    def process(self, img_a, img_b=None):
        if self.is_bypassed():
            return img_a if img_a is not None else self._last_output

        mode  = dpg.get_value(self.mode_id)
        thresh = float(dpg.get_value(self.threshold_id))

        def binarize(img):
            if img is None:
                return None
            # Images are float32 0-1 RGB — average channels to get luminance
            gray = np.mean(img, axis=2).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
            return gray >= thresh

        m_a = binarize(img_a)
        m_b = binarize(img_b)

        if mode == "NOT":
            if m_a is None:
                return self._last_output
            result = ~m_a
        elif mode == "AND":
            if m_a is None or m_b is None:
                return self._last_output
            result = m_a & m_b
        elif mode == "OR":
            if m_a is None:
                return self._last_output
            result = m_a | m_b if m_b is not None else m_a
        elif mode == "XOR":
            if m_a is None or m_b is None:
                return self._last_output
            result = m_a ^ m_b
        elif mode == "NAND":
            if m_a is None or m_b is None:
                return self._last_output
            result = ~(m_a & m_b)
        else:  # NOR
            if m_a is None or m_b is None:
                return self._last_output
            result = ~(m_a | m_b)

        out = result.astype(np.float32)
        out3 = np.stack([out, out, out], axis=2)
        self._last_output = out3
        return out3
