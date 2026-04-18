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
        self.reset_id = dpg.generate_uuid()
        self.info_id = dpg.generate_uuid()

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

            dpg.add_separator()
            dpg.add_button(
                label="Reset Accumulator",
                tag=self.reset_id,
                callback=self.reset
            )
            # Live frame counter so the user can see accumulation progress
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()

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
            return self._accumulator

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
        edge_multiplier = np.where(edge_mag > 0.0, edge_scale, 1.0)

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

        # 8. NORMALIZE ACCUMULATED BUFFER TO 0-1
        #    Matches normalizeAndCreateImage() in the original sketch.
        acc_min = float(self._accumulator.min())
        acc_max = float(self._accumulator.max())

        if acc_max > acc_min:
            normalized = (self._accumulator - acc_min) / (acc_max - acc_min)
        else:
            normalized = np.zeros_like(self._accumulator)

        # Final safety clip so nothing outside 0-1 reaches the viewer.
        normalized = np.clip(normalized, 0.0, 1.0)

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
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return self._accumulator

        img = np.clip(input_image.astype(np.float32), 0.0, 1.0)

        if self._accumulator is None or self._accumulator.shape != img.shape:
            self._accumulator = self._init_value(img.shape)
            self._frame_count = 0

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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Averaged Out")

        self._buffer = deque()

    def reset(self, sender=None, data=None):
        self._buffer.clear()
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
        self.blur_id        = dpg.generate_uuid()
        self.thresh_id      = dpg.generate_uuid()
        self.below_id       = dpg.generate_uuid()
        self.edge_str_id    = dpg.generate_uuid()
        self.nonedge_id     = dpg.generate_uuid()
        self.decay_id       = dpg.generate_uuid()
        self.max_scroll_id  = dpg.generate_uuid()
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
                label="Non-Edge Blend",
                default_value=0.09,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.nonedge_id
            )
            dpg.add_slider_float(
                label="Decay",
                default_value=1.0,
                min_value=0.9, max_value=1.0,
                width=140, tag=self.decay_id
            )
            dpg.add_slider_int(
                label="Max Scroll (px)",
                default_value=200,
                min_value=1, max_value=2000,
                width=140, tag=self.max_scroll_id
            )
            dpg.add_separator()
            dpg.add_slider_int(
                label="Sample X",
                default_value=0,
                min_value=0, max_value=4000,
                width=140, tag=self.sample_x_id
            )
            dpg.add_slider_int(
                label="Section Width",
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
                items=["Right", "Left"],
                default_value="Right",
                width=100, tag=self.step_dir_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset Canvas", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Scroll: 0", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Scroll Composite Out")

        self._canvas          = None
        self._offset          = 0
        self._current_sample  = None   # live X when Sample Step is on

    def reset(self, sender=None, data=None):
        self._canvas         = None
        self._offset         = 0
        self._current_sample = None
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
        max_scroll = dpg.get_value(self.max_scroll_id)
        use_step   = dpg.get_value(self.step_toggle_id)
        step_size  = dpg.get_value(self.step_size_id)
        step_dir   = dpg.get_value(self.step_dir_id)
        section_w  = min(dpg.get_value(self.section_w_id), w)

        # Determine which X column to sample from this frame
        if use_step:
            if self._current_sample is None:
                self._current_sample = float(dpg.get_value(self.sample_x_id))
            sample_x = int(round(self._current_sample))
            if step_dir == "Right":
                self._current_sample = min(self._current_sample + step_size, w - section_w)
            else:
                self._current_sample = max(self._current_sample - step_size, 0.0)
        else:
            self._current_sample = None
            sample_x = dpg.get_value(self.sample_x_id)

        # Clamp sample window within source width
        x0_src = min(sample_x, max(0, w - section_w))
        x1_src = min(x0_src + section_w, w)
        src_strip = img[:, x0_src:x1_src, :]   # (H, section_w, 3) vertical strip
        strip_w = src_strip.shape[1]
        if strip_w == 0:
            return self._canvas

        canvas_w = strip_w + max_scroll

        # Initialise canvas on first frame or when canvas size changes
        if self._canvas is None or self._canvas.shape != (h, canvas_w, 3):
            bg = 1.0 if mode == "Black Edge Focus" else 0.0
            self._canvas = np.full((h, canvas_w, 3), bg, dtype=np.float32)
            self._offset = 0

        # Apply pre-blur to the strip
        src_uint8 = (src_strip * 255).astype(np.uint8)
        if blur_r > 0:
            k = blur_r * 2 + 1
            src_uint8 = cv2.GaussianBlur(src_uint8, (k, k), 0)

        src_f = src_uint8.astype(np.float32) / 255.0

        # Grayscale brightness of the strip
        brightness = np.mean(src_f[:, :, :3], axis=2)  # (H, strip_w)

        # Build binary mask using threshold — "Below" inverts the region of interest
        if below:
            bin_mask = (brightness < thresh).astype(np.uint8)
        else:
            bin_mask = (brightness >= thresh).astype(np.uint8)

        # Edge = pixels inside the mask whose neighbor is outside (erode trick)
        eroded    = cv2.erode(bin_mask, np.ones((3, 3), np.uint8), iterations=1)
        edge_mask = (bin_mask == 1) & (eroded == 0)

        # Mode sets what color edge pixels blend toward
        if mode == "White Edge Focus":
            target_color = 1.0
            away_color   = 0.0
        else:
            target_color = 0.0
            away_color   = 1.0

        edge_mask_3 = np.dstack([edge_mask] * 3).astype(np.float32)

        # Scale blend strength by 1/section_w so a wider strip doesn't
        # over-accumulate — each canvas pixel gets painted section_w times,
        # so we divide to keep the cumulative effect consistent.
        scale = 1.0 / max(strip_w, 1)
        edge_str_s = edge_str * scale
        nonedge_s  = nonedge  * scale

        # Blend this strip into the canvas at the current scroll offset
        cx0 = self._offset
        cx1 = min(cx0 + strip_w, canvas_w)
        paste_w = cx1 - cx0
        if paste_w <= 0:
            return np.clip(self._canvas, 0.0, 1.0)

        canvas_slice = self._canvas[:, cx0:cx1, :]
        src_slice    = src_f[:, :paste_w, :]
        edge_slice   = edge_mask_3[:, :paste_w, :]

        canvas_slice = np.where(
            edge_slice > 0,
            canvas_slice * (1.0 - edge_str_s) + target_color * edge_str_s,
            canvas_slice * (1.0 - nonedge_s)  + away_color  * nonedge_s
        ).astype(np.float32)

        self._canvas[:, cx0:cx1, :] = canvas_slice

        # Global decay
        if decay < 1.0:
            self._canvas *= decay

        # Advance scroll position
        if self._offset < max_scroll:
            self._offset += 1

        dpg.set_value(self.info_id, f"Scroll: {self._offset}/{max_scroll}  SrcX: {x0_src}")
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
        self.reset_id    = dpg.generate_uuid()
        self.info_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image Stream In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Max Brightness Accumulator")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Add Factor",
                default_value=0.08,
                min_value=0.001, max_value=1.0,
                width=140, tag=self.add_id
            )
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
            dpg.add_separator()
            dpg.add_button(label="Reset", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        self._accumulator  = None
        self._frame_count  = 0

    def reset(self, sender=None, data=None):
        """Clear the accumulation buffer."""
        self._accumulator = None
        self._frame_count = 0
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return self._accumulator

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

        # Accumulate brightness contribution
        self._accumulator += gray * add_factor
        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        acc_max = float(self._accumulator.max())
        if acc_max == 0:
            return np.zeros((*gray.shape, 3), dtype=np.float32)

        # Soft dark-floor: pixels in bottom 10% of range are compressed
        low_ceil = acc_max * 0.1
        low_mask = self._accumulator < low_ceil

        normalized = np.where(
            low_mask,
            (self._accumulator / (low_ceil + 1e-8)) * 0.5 * sub_factor,
            self._accumulator / acc_max
        ).astype(np.float32)

        # Gamma correction: pow(val, 1/gamma)
        normalized = np.clip(normalized, 0.0, 1.0)
        normalized = np.power(normalized, 1.0 / max(gamma, 0.01))
        normalized = np.clip(normalized, 0.0, 1.0)

        return np.dstack((normalized, normalized, normalized)).astype(np.float32)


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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Filtered Out")

        self._reference  = None   # last accepted frame
        self._in_count   = 0
        self._out_count  = 0

    def reset(self, sender=None, data=None):
        """Clear the stored reference frame."""
        self._reference = None
        self._in_count  = 0
        self._out_count = 0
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
    Stacks frames into a composite using a position-based brightness curve.
    Earlier frames in the batch contribute less; frames in the middle of the
    sequence contribute most (controlled by the Power Factor).
    Dark pixels are handled separately: they softly dampen the existing result
    rather than brightening it.

    HOW IT WORKS:
      For frame N of an expected Total:
        weight = (1 - N/Total) * (N/Total)^PF * 255
      Pixels above Brightness Threshold: add weight to existing result.
      Pixels below threshold: slightly nudge result toward black (Dark Dampen).
      The accumulated result is normalised to 0-1 at output time.

    WORKFLOW:
      1. Connect an image sequence to the input.
      2. Set Total Frames to match the number of frames in your batch.
      3. Click Reset and run the batch.
      4. Tweak Power Factor — higher = weight concentrated toward later frames.

    PARAMETERS:
      Total Frames       — expected number of frames in the batch.
      Power Factor (PF)  — controls where the weight peak falls (default 7.0).
      Brightness Thresh  — 0-1 cutoff; below this pixels are darkened not brightened.
      Dark Dampen        — how aggressively below-threshold pixels pull toward black.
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

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Brightness Stacker")
            dpg.add_separator()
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
            dpg.add_slider_float(
                label="Brightness Thresh",
                default_value=0.235,   # 60/255 from original
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_float(
                label="Dark Dampen",
                default_value=0.009,   # alphaBlack=0.0088 from original
                min_value=0.0, max_value=0.1,
                width=140, tag=self.dampen_id
            )
            dpg.add_separator()
            dpg.add_button(label="Reset", tag=self.reset_id, callback=self.reset)
            dpg.add_text("Frames: 0", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Composite Out")

        self._accumulator = None
        self._frame_count = 0

    def reset(self, sender=None, data=None):
        self._accumulator = None
        self._frame_count = 0
        dpg.set_value(self.info_id, "Frames: 0")

    def process(self, input_image):
        if input_image is None:
            return None
        if not BaseNode._advancing:
            return self._accumulator

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        if self._accumulator is None or self._accumulator.shape[:2] != (h, w):
            self._accumulator = np.zeros((h, w, 3), dtype=np.float32)
            self._frame_count = 0

        total   = max(dpg.get_value(self.total_id), 1)
        pf      = dpg.get_value(self.pf_id)
        thresh  = dpg.get_value(self.thresh_id)
        dampen  = dpg.get_value(self.dampen_id)

        # Position-based weight (0-1 scale, original was 0-255)
        t = float(self._frame_count) / total
        weight = (1.0 - t) * (t ** pf)

        # Brightness of incoming frame
        brightness = np.mean(img[:, :, :3], axis=2, keepdims=True)  # (H,W,1)
        bright_mask = brightness >= thresh   # (H,W,1)

        # Bright pixels: add weight to accumulator
        self._accumulator = np.where(
            bright_mask,
            self._accumulator + weight,
            # Dark pixels: nudge toward black
            self._accumulator * (1.0 - dampen)
        ).astype(np.float32)

        self._frame_count += 1
        dpg.set_value(self.info_id, f"Frames: {self._frame_count}")

        # Normalise to 0-1 for output
        acc_max = float(self._accumulator.max())
        if acc_max > 0:
            out = np.clip(self._accumulator / acc_max, 0.0, 1.0)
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
    Creates a black-and-white mask from an image based on color similarity.
    Pixels that closely match the Target Color become black (or white with
    Invert enabled); everything else becomes white (or black).

    This is useful for isolating a specific color in a scene — for example,
    masking out a background color or pulling a single hue out of a sequence.

    HOW IT WORKS:
      For every pixel, the node calculates the straight-line distance between
      that pixel's color and the Target Color in RGB space.
      If the distance is below the Threshold, the pixel is a "match" → black.
      Everything else → white.
      Toggle Invert to flip so matched pixels become white instead.

    WORKFLOW:
      1. Connect an image source to the input.
      2. Click the Target Color swatch to open the color picker and choose
         the color you want to mask.
      3. Adjust Threshold until the mask captures the right pixels.
         Low values = tight/exact match. High values = loose/broad match.
      4. Use Invert if you want matched pixels to be white instead of black.
      5. Connect the Mask Out to a Viewer or downstream processor.

    PARAMETERS:
      Target Color — the reference color to match against.
      Threshold    — maximum RGB distance to count as a match (0–441).
                     0 = exact match only. ~90 = moderate. ~200 = very loose.
      Invert       — flip the output so matched = white, non-matched = black.
    """

    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.color_id     = dpg.generate_uuid()
        self.threshold_id = dpg.generate_uuid()
        self.invert_id    = dpg.generate_uuid()

        # INPUT PIN
        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        # CONTROLS
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Mask")
            dpg.add_separator()

            # Color picker swatch — returns [R, G, B, A] in 0-255
            dpg.add_color_edit(
                label="Target Color",
                default_value=[255, 0, 0, 255],
                tag=self.color_id,
                no_alpha=True,
                width=140
            )

            # Threshold: max Euclidean RGB distance to count as a match.
            # sqrt(255^2 * 3) ≈ 441 is the theoretical maximum distance.
            dpg.add_slider_float(
                label="Threshold",
                default_value=90.0,
                min_value=0.0, max_value=441.0,
                width=140,
                tag=self.threshold_id
            )

            dpg.add_checkbox(
                label="Invert (match=white)",
                default_value=False,
                tag=self.invert_id
            )

        self.add_bypass_control()

        # OUTPUT PIN
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Mask Out")

    # ------------------------------------------------------------------
    def process(self, input_image):
        """
        Compare each pixel to the target color and return a B&W mask.
        Matched pixels → black (0.0). Non-matched → white (1.0).
        Flip with Invert if you need the opposite convention.
        """
        if input_image is None:
            return None

        # Convert float32 0-1 image to 0-255 scale for distance math
        img = (np.clip(input_image, 0.0, 1.0) * 255.0).astype(np.float32)

        # Read target color — color_edit returns [R, G, B, A] in 0-255
        rgba = dpg.get_value(self.color_id)
        target = np.array([rgba[0], rgba[1], rgba[2]], dtype=np.float32)

        threshold = dpg.get_value(self.threshold_id)
        invert    = dpg.get_value(self.invert_id)

        # Euclidean distance per pixel in RGB space — shape (H, W)
        diff = img[:, :, :3] - target
        dist = np.sqrt(np.sum(diff ** 2, axis=2))

        # Matched pixels (within threshold) → 0.0 (black)
        # Non-matched pixels                → 1.0 (white)
        mask = np.where(dist < threshold, 0.0, 1.0).astype(np.float32)

        if invert:
            mask = 1.0 - mask

        # Return as 3-channel image so it flows into the rest of the pipeline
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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Flow Out")

        # Internal state — previous frame kept between calls
        self._prev_gray = None

    def reset(self, sender=None, data=None):
        self._prev_gray = None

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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Variance Out")

        self._buffer = deque()

    def reset(self, sender=None, data=None):
        self._buffer.clear()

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
                               min_value=2, max_value=60, width=120, tag=self.buf_id)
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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Map Out")

        self._buffer = deque()   # stores grayscale frames only — 3x less RAM than RGB

    def reset(self, sender=None, data=None):
        self._buffer.clear()

    def process(self, input_image):
        if input_image is None:
            return None

        buf_size = dpg.get_value(self.buf_id)
        mode     = dpg.get_value(self.mode_id)

        # Store grayscale brightness only — saves 3x memory vs full RGB
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2).astype(np.float32)
        else:
            gray = input_image.astype(np.float32)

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

        # --- Vectorized: replaces the Python for-loop entirely ---

        # Stack all grayscale frames: (N, H, W)
        stack = np.stack(list(self._buffer), axis=0)

        # Brightness as (N, H, W, 1) ready for color broadcasting
        bright = stack[:, :, :, np.newaxis]

        # Color gradient across the buffer: (N, 3) → (N, 1, 1, 3)
        t_vals = np.linspace(0.0, 1.0, n, dtype=np.float32)          # (N,)
        colors = (early[np.newaxis, :] * (1.0 - t_vals[:, np.newaxis])
                  + late[np.newaxis, :] *         t_vals[:, np.newaxis])  # (N, 3)
        colors = colors[:, np.newaxis, np.newaxis, :]                  # (N, 1, 1, 3)

        # Apply color tint to each frame's brightness: (N, H, W, 3)
        tinted = bright * colors

        # Collapse N frames into one canvas in a single numpy call
        if mode == "Add (Accumulate)":
            canvas = np.sum(tinted, axis=0)
        else:
            canvas = np.max(tinted, axis=0)

        return np.clip(canvas, 0, 1).astype(np.float32)


class ColorApplyNode(BaseNode):
    """
    Color Apply
    -----------
    Puts your original photo colors back into a grayscale mask or
    processed image.

    TWO INPUTS:
      Mask In   — the grayscale result of your processing chain
                  (edges, accumulator, distance field, etc.).
                  Bright pixels here = "show color", black = "show nothing".
      Color In  — the original full-color photo from your loader.

    HOW IT WORKS:
      The mask's brightness is used as a luminance map to reveal the
      color source.  Choose a blend mode to control exactly how they mix:

      Multiply   — mask brightness × color.  The most natural: dark mask
                   areas go black, bright mask areas show the photo at
                   full saturation.  Great for edge maps.
      Screen     — inverts both, multiplies, inverts back.  Lightens the
                   result; bright mask areas become very vivid.
      Overlay    — combines Multiply and Screen based on the color value.
                   Keeps midtones and punches up contrast.
      Color Only — ignores mask brightness entirely and outputs the color
                   source cropped to wherever the mask is non-zero.
                   Use this to see the photo exactly where your edges live.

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
                ["Multiply", "Screen", "Overlay", "Color Only"],
                default_value="Multiply", label="Mode",
                width=130, tag=self.mode_id
            )
            dpg.add_slider_float(
                label="Strength", default_value=1.0,
                min_value=0.0, max_value=2.0,
                width=130, tag=self.strength_id
            )
            dpg.add_text("Background Color:")
            dpg.add_color_edit(
                default_value=(0, 0, 0, 255),
                tag=self.bg_color_id, width=130,
                no_alpha=True
            )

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

        mode = dpg.get_value(self.mode_id)
        strength = dpg.get_value(self.strength_id)

        # Background color for masked-out (black) areas
        rgba = dpg.get_value(self.bg_color_id)
        bg = np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)

        if mode == "Multiply":
            result = c * lum3
        elif mode == "Screen":
            result = 1.0 - (1.0 - c) * (1.0 - lum3)
        elif mode == "Overlay":
            low  = 2.0 * c * lum3
            high = 1.0 - 2.0 * (1.0 - c) * (1.0 - lum3)
            result = np.where(lum3 < 0.5, low, high)
        else:  # Color Only
            result = np.where(lum3 > 0.01, c, 0.0)

        # Blend strength: lerp between the color source and the result
        if strength != 1.0:
            result = c + (result - c) * strength

        result = np.clip(result, 0.0, 1.0).astype(np.float32)

        # Replace black (mask=0) areas with background color
        result = np.where(lum3 < 0.01, bg, result)

        return result.astype(np.float32)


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

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.add_id     = dpg.generate_uuid()
        self.sub_id     = dpg.generate_uuid()
        self.gamma_id   = dpg.generate_uuid()
        self.bg_color_id = dpg.generate_uuid()
        self.reset_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Color In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Color Max Accumulator")
            dpg.add_slider_float(label="Blend In",   default_value=0.4,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.add_id)
            dpg.add_slider_float(label="White Gate",  default_value=0.15,
                                 min_value=0.0, max_value=0.5, width=130, tag=self.sub_id)
            dpg.add_slider_float(label="Gamma",       default_value=1.15,
                                 min_value=0.1, max_value=3.0, width=130, tag=self.gamma_id)
            dpg.add_text("Background Color:")
            dpg.add_color_edit(
                default_value=(0, 0, 0, 255),
                tag=self.bg_color_id, width=130,
                no_alpha=True
            )
            dpg.add_button(label="Reset", callback=self._reset)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Out")

        self._accumulator = None

    def _reset(self, s=None, d=None):
        self._accumulator = None

    def process(self, input_image):
        if input_image is None:
            return self._accumulator
        # Don't accumulate on slider-drag refreshes — only on real frame advances
        if not BaseNode._advancing:
            return self._accumulator

        # Ensure 3-channel float
        img = np.clip(input_image.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.shape[2] > 3:
            img = img[:, :, :3]

        blend_in   = dpg.get_value(self.add_id)
        white_gate = dpg.get_value(self.sub_id)
        gamma      = dpg.get_value(self.gamma_id)

        if self._accumulator is None or self._accumulator.shape != img.shape:
            rgba = dpg.get_value(self.bg_color_id)
            bg = np.array([rgba[0]/255.0, rgba[1]/255.0, rgba[2]/255.0], dtype=np.float32)
            self._accumulator = np.tile(bg, (img.shape[0], img.shape[1], 1)).astype(np.float32)

        # --- Chroma-based update: white can NEVER overwrite a colored pixel ---
        #
        # Chroma = max_channel - min_channel.
        #   White/grey → chroma ≈ 0   (no hue, no contribution)
        #   Any saturated color → chroma > 0  (contributes)
        #
        # A pixel in the NEW frame only wins over the ACCUMULATOR pixel
        # if the new pixel's chroma is >= the accumulated pixel's chroma.
        # This means once a colored pixel is painted in, white fog or a
        # bright background in a later frame cannot erase it.
        new_max = np.max(img, axis=2)               # (H, W)
        new_min = np.min(img, axis=2)
        new_chroma = new_max - new_min              # 0 = grey/white, >0 = color

        acc_max = np.max(self._accumulator, axis=2)
        acc_min = np.min(self._accumulator, axis=2)
        acc_chroma = acc_max - acc_min

        # Hard gate: ignore pixels that are near-white (chroma below threshold)
        can_update = (new_chroma >= acc_chroma) & (new_chroma > white_gate)
        can_update3 = can_update[:, :, np.newaxis]   # broadcast to 3 channels

        # Blend the new color into the accumulator where update is allowed
        self._accumulator = np.where(
            can_update3,
            self._accumulator * (1.0 - blend_in) + img * blend_in,
            self._accumulator
        )
        self._accumulator = np.clip(self._accumulator, 0.0, 1.0)

        result = np.power(self._accumulator, 1.0 / gamma)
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

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Color Out")

        self._accumulator = None

    def _reset(self, s=None, d=None):
        self._accumulator = None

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
        self.radius_id  = dpg.generate_uuid()
        self.eps_id     = dpg.generate_uuid()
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
                label="Radius", default_value=12,
                min_value=1, max_value=64,
                width=140, tag=self.radius_id
            )
            dpg.add_slider_float(
                label="Epsilon", default_value=0.02,
                min_value=0.0001, max_value=0.5,
                width=140, tag=self.eps_id
            )
            dpg.add_separator()
            dpg.add_checkbox(label="Binarise output", default_value=False,
                             tag=self.binary_id)
            dpg.add_slider_float(
                label="Threshold", default_value=0.5,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )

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

        radius  = dpg.get_value(self.radius_id)
        epsilon = dpg.get_value(self.eps_id)

        # Resize mask to match guide if needed
        if m.shape[:2] != g.shape[:2]:
            m = cv2.resize(m, (g.shape[1], g.shape[0]),
                           interpolation=cv2.INTER_LINEAR)

        # Apply guided filter — use box-filter approximation (no extra deps needed)
        result = self._guided_filter_approx(m, g, radius, epsilon)

        # Optionally binarise
        if dpg.get_value(self.binary_id):
            thresh = dpg.get_value(self.thresh_id)
            result = (result >= thresh).astype(np.float32)

        # Return as 3-channel so it works with all downstream nodes
        result = np.clip(result, 0.0, 1.0)
        return np.dstack([result, result, result]).astype(np.float32)

    def _guided_filter_approx(self, mask, guide, r, eps):
        """Fast box-filter approximation of the guided filter."""
        # Convert guide to grayscale for single-channel computation
        if guide.ndim == 3:
            guide_gray = np.mean(guide[:, :, :3], axis=2).astype(np.float32)
        else:
            guide_gray = guide.astype(np.float32)

        p = mask.astype(np.float32)
        I = guide_gray

        ksize = 2 * r + 1

        mean_I  = cv2.boxFilter(I, cv2.CV_32F, (ksize, ksize))
        mean_p  = cv2.boxFilter(p, cv2.CV_32F, (ksize, ksize))
        mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (ksize, ksize))
        mean_II = cv2.boxFilter(I * I, cv2.CV_32F, (ksize, ksize))

        cov_Ip  = mean_Ip - mean_I * mean_p
        var_I   = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I

        mean_a = cv2.boxFilter(a, cv2.CV_32F, (ksize, ksize))
        mean_b = cv2.boxFilter(b, cv2.CV_32F, (ksize, ksize))

        return np.clip(mean_a * I + mean_b, 0.0, 1.0).astype(np.float32)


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
