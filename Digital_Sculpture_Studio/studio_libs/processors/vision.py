import dearpygui.dearpygui as dpg
import cv2
import numpy as np
from ..base import BaseNode

# --- TOOL 1: MORPHOLOGY (Erode/Dilate) ---
class MorphNode(BaseNode):
    """
    Morphology (Vision Tool)
    ------------------------
    Grows or shrinks bright regions in an image using mathematical morphology.

    MODES:
      Dilate (Expand)  — makes bright/white areas larger. Good for thickening
                         edges or filling small gaps in a mask.
      Erode  (Shrink)  — makes bright areas smaller. Good for trimming noisy
                         edge halos or cleaning up a mask's borders.
      Blur             — applies a Gaussian blur. Softens edges and reduces
                         high-frequency noise before further processing.

    STRENGTH — number of iterations (Dilate/Erode) or kernel size (Blur).
               Higher = stronger effect.

    BYPASS — pass the image through unchanged while keeping the node wired.
    """
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.mode_id = dpg.generate_uuid()
        self.iter_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_combo(["Dilate (Expand)", "Erode (Shrink)", "Blur"], label="Mode", default_value="Dilate (Expand)", width=120, tag=self.mode_id)
            dpg.add_slider_int(label="Strength", default_value=1, min_value=1, max_value=30, width=100, tag=self.iter_id)

        self.add_bypass_control()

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
    """
    Threshold Cut
    -------------
    Converts a grayscale image into a hard black-and-white mask by cutting
    off everything below a brightness threshold.

    MODES:
      Auto (mean-based) — threshold is calculated automatically from the
                          average brightness of the frame. Use Bias Offset
                          to nudge it up (darker mask) or down (brighter mask).
                          Good for footage with consistent lighting.
      Hard Cutoff       — you set the exact threshold manually with the
                          Cutoff slider. Use when lighting is stable and
                          you want precise, repeatable control.

    BIAS OFFSET — shifts the auto threshold up or down (-0.5 to +0.5).
    CUTOFF      — manual threshold level (0 = all white, 1 = all black).
    """
    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.bias_id    = dpg.generate_uuid()
        self.cutoff_id  = dpg.generate_uuid()
        self.info_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Raw Image")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            # Mode selector: Auto (mean-based) or Hard Cutoff (manual)
            dpg.add_combo(
                ["Auto (mean-based)", "Hard Cutoff"],
                default_value="Auto (mean-based)",
                width=150, tag=self.mode_id,
                callback=self._on_mode_change
            )
            # Auto mode: bias slider
            dpg.add_slider_float(
                label="Bias Offset",
                default_value=0.0, min_value=-0.5, max_value=0.5,
                width=120, tag=self.bias_id
            )
            # Hard cutoff mode: manual threshold (hidden by default)
            dpg.add_slider_float(
                label="Cutoff",
                default_value=0.5, min_value=0.0, max_value=1.0,
                width=120, tag=self.cutoff_id, show=False
            )
            dpg.add_text("Limit: ---", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Corrected Mask")

    def _on_mode_change(self, sender, value):
        """Show/hide controls depending on which mode is selected."""
        is_hard = (value == "Hard Cutoff")
        dpg.configure_item(self.bias_id,   show=not is_hard)
        dpg.configure_item(self.cutoff_id, show=is_hard)

    def process(self, input_image):
        if input_image is None: return None

        if len(input_image.shape) == 3:
            grayscale = np.mean(input_image, axis=2)
        else:
            grayscale = input_image

        mode = dpg.get_value(self.mode_id)

        if mode == "Hard Cutoff":
            limit = dpg.get_value(self.cutoff_id)
        else:
            # Auto: mean brightness + bias
            bias  = dpg.get_value(self.bias_id)
            limit = float(np.mean(grayscale)) + bias

        try:
            dpg.set_value(self.info_id, f"Limit: {limit:.3f}")
        except: pass

        mask = (grayscale > limit).astype(np.float32)
        return np.dstack((mask, mask, mask))

# --- TOOL 3: TIME FEEDBACK (The Ghost Node) ---
# --- TOOL 3: TIME FEEDBACK (Self-Healing) ---
class TimeFeedbackNode(BaseNode):
    """
    Time Ghost
    ----------
    Blends each incoming frame with a fading memory of recent frames,
    creating motion trails and ghosting effects.

    GHOST FRAMES — how many past frames linger in the trail.
                   0  = no ghost, pass-through.
                   1  = very light, one-frame echo.
                   5  = medium trail, motion smears over ~5 frames.
                   15 = long heavy ghost, slow-moving forms leave a
                        persistent afterimage.

    HOW IT WORKS:
      decay = frames / (frames + 1)
      output = new_frame * (1 - decay) + memory * decay
      Memory updates each frame, so older frames fade exponentially.

    FREEZE TRAIL — holds the current ghost frozen, stops updating.
    RESET MEMORY — clears the trail completely and starts fresh.
    """
    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.factor_id = dpg.generate_uuid()
        self.reset_id  = dpg.generate_uuid()
        self.freeze_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Stream")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_slider_int(label="Ghost Frames",
                               default_value=3,
                               min_value=0, max_value=15,
                               width=120, tag=self.factor_id)
            dpg.add_checkbox(label="Freeze Trail", tag=self.freeze_id)
            dpg.add_button(label="Reset Memory", callback=self.reset_memory, tag=self.reset_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Smoothed Out")

        self.last_frame = None

    def reset_memory(self):
        self.last_frame = None

    def process(self, input_image):
        if input_image is None: return None
        
        # 1. HANDLE FREEZE
        is_frozen = dpg.get_value(self.freeze_id)
        if is_frozen and self.last_frame is not None:
            return self.last_frame
        
        # 2. HANDLE SHAPE MISMATCH (The Crash Fix)
        # If we have memory, but it's the wrong size/shape...
        if self.last_frame is not None and self.last_frame.shape != input_image.shape:
            # ...Forget the old memory immediately!
            self.last_frame = None
        
        # 3. INITIALIZE MEMORY (First frame or after reset)
        if self.last_frame is None:
            self.last_frame = input_image
            return input_image
        
        # 4. BLEND — convert frame count to decay factor
        frames = dpg.get_value(self.factor_id)
        if frames == 0:
            return input_image          # 0 frames = no ghost, pass straight through
        ghost_factor = frames / (frames + 1.0)
        blended = (input_image * (1.0 - ghost_factor)) + (self.last_frame * ghost_factor)
        
        self.last_frame = blended
        return blended
    # --- TOOL 4: EDGE DETECTION (The All-in-One) ---
# --- TOOL 4: EDGE DETECTION (Crash-Proof) ---
class EdgeFinderNode(BaseNode):
    """
    Edge Engine
    -----------
    Detects edges and boundaries in an image. Each algorithm finds edges
    differently — experiment to see which suits your footage.

    MODES:
      Canny (Clean Lines)    — sharp, thin, well-defined edges. Val 1 = low
                               threshold, Val 2 = high threshold. Best for
                               clean structured footage.
      Sobel (Gradients)      — gradient-based, produces thicker softer edges
                               that fade with slope. Good for organic forms.
      Laplacian (Roughness)  — finds all rapid brightness changes. Very
                               sensitive to texture and noise. Great for
                               accumulator workflows.
      Morph Gradient         — dilate minus erode. Produces clean outlines
                               around shapes. Good for silhouette work.
      Median Blur (Despeckle)— not an edge finder; smooths out noise and
                               speckle. Use before other edge modes.

    VAL 1 / VAL 2      — thresholds that control edge sensitivity.
    PRE-BLUR PASSES    — apply Gaussian blur before edge detection to reduce
                         noise artifacts (0 = off, 1-5 = increasingly smooth).
    """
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
# --- TOOL 5: CROP (Region of Interest) ---
class CropNode(BaseNode):
    """
    Crop Tool
    ---------
    Cuts a rectangular region of interest from the image. All coordinates
    are normalized (0.0 to 1.0) so the crop works at any resolution.

    LEFT (X)  — horizontal start of the crop window (0 = far left).
    TOP  (Y)  — vertical start of the crop window (0 = top).
    WIDTH     — width of the crop as a fraction of the image (1.0 = full width).
    HEIGHT    — height of the crop as a fraction of the image (1.0 = full height).

    Example: Left=0.25, Top=0.25, Width=0.5, Height=0.5 crops the
    center quarter of the image.
    """
    def build_ui(self):
        self.input_id = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        
        self.x_id = dpg.generate_uuid()
        self.y_id = dpg.generate_uuid()
        self.w_id = dpg.generate_uuid()
        self.h_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Region of Interest (0.0 - 1.0)")
            # We use normalized coordinates (0% to 100%) so it works on any resolution
            dpg.add_slider_float(label="Left (X)", default_value=0.0, max_value=1.0, width=100, tag=self.x_id)
            dpg.add_slider_float(label="Top (Y)", default_value=0.0, max_value=1.0, width=100, tag=self.y_id)
            dpg.add_slider_float(label="Width", default_value=1.0, max_value=1.0, width=100, tag=self.w_id)
            dpg.add_slider_float(label="Height", default_value=1.0, max_value=1.0, width=100, tag=self.h_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Cropped Out")

    def process(self, input_image):
        if input_image is None: return None
        
        h, w = input_image.shape[:2]
        
        # Get normalized values
        nx = dpg.get_value(self.x_id)
        ny = dpg.get_value(self.y_id)
        nw = dpg.get_value(self.w_id)
        nh = dpg.get_value(self.h_id)
        
        # Convert to pixels
        ix = int(nx * w)
        iy = int(ny * h)
        iw = int(nw * w)
        ih = int(nh * h)
        
        # Clamp values to ensure we don't crash by cropping outside
        ix = max(0, min(ix, w-1))
        iy = max(0, min(iy, h-1))
        # Ensure width/height don't go off edge
        iw = max(1, min(iw, w - ix))
        ih = max(1, min(ih, h - iy))
        
        # Slicing (The magic line)
        return input_image[iy:iy+ih, ix:ix+iw]

# --- TOOL 6: BLOB DETECTOR ---
class BlobDetectorNode(BaseNode):
    """
    Blob Detector
    -------------
    Finds circular blobs (bubbles, spots, dots) in an image using OpenCV's
    SimpleBlobDetector. Outputs the original image with detected circles
    drawn on top, so you can see what was found.

    PARAMETERS:
      Min Radius / Max Radius — size range (in pixels) to search for blobs.
      Min Brightness  — only find blobs brighter than this threshold (0–1).
      Draw Color      — color of the circles drawn on the output image.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.min_r_id   = dpg.generate_uuid()
        self.max_r_id   = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Blob Detection")
            dpg.add_slider_int(label="Min Radius", default_value=5,   min_value=1,  max_value=200, width=120, tag=self.min_r_id)
            dpg.add_slider_int(label="Max Radius", default_value=50,  min_value=2,  max_value=500, width=120, tag=self.max_r_id)
            dpg.add_slider_float(label="Min Brightness", default_value=0.3, max_value=1.0, width=120, tag=self.thresh_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Annotated Out")

    def process(self, input_image):
        import cv2
        if input_image is None:
            return None

        min_r  = dpg.get_value(self.min_r_id)
        max_r  = dpg.get_value(self.max_r_id)
        thresh = dpg.get_value(self.thresh_id)

        # Convert to uint8 grayscale for HoughCircles
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2)
        else:
            gray = input_image
        gray8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)

        # Light blur to reduce noise before detection
        blurred = cv2.GaussianBlur(gray8, (5, 5), 0)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(min_r * 2, 10),
            param1=50,
            param2=30,
            minRadius=min_r,
            maxRadius=max_r,
        )

        # Draw on a copy of the input (RGB)
        if len(input_image.shape) == 2:
            out = np.dstack([input_image] * 3).copy()
        else:
            out = input_image[:, :, :3].copy()

        if circles is not None:
            circles_i = np.round(circles[0, :]).astype(int)
            for (cx, cy, r) in circles_i:
                # Only draw circles where the blob is bright enough
                if 0 <= cy < gray.shape[0] and 0 <= cx < gray.shape[1]:
                    if gray[cy, cx] < thresh:
                        continue
                # Outer circle — cyan
                cv2.circle(out, (cx, cy), r,     (0.0, 1.0, 1.0), 2)
                # Center dot — red
                cv2.circle(out, (cx, cy), 2,     (1.0, 0.2, 0.0), -1)

        return out.astype(np.float32)


# --- TOOL 6b: CONTOUR BLOB TRACKER ---
class ContourBlobNode(BaseNode):
    """
    Contour Blob Tracker
    --------------------
    Finds connected bright regions by tracing their outer contour and marks
    the true centroid of each one.  Works correctly for HOLLOW rings and
    irregular shapes — unlike the Blob Detector which needs solid filled regions.

    HOW IT WORKS:
      1. Thresholds the image (manual level or Auto/Otsu).
      2. Optionally averages the binary mask over several frames to suppress
         flicker before detecting — stable rims survive, transient noise drops out.
      3. Finds the outer contour of each connected bright region.
      4. Uses image moments to compute the centroid of the enclosed area.
      5. Draws contours and/or centroids on the output image.

    PARAMETERS:
      Normalize   — stretch each frame's histogram to 0–1 before thresholding.
                    Fixes frames where the overall brightness shifts — the
                    threshold then always means the same fraction of each
                    frame's own range regardless of accumulator state.
                    Turn this on first; it solves most inconsistency problems.
      Threshold   — brightness cutoff after normalisation (or raw if off).
                    Ignored when Auto Threshold is on.
      Auto Thresh — Otsu's method: automatically finds the best split between
                    dark background and bright rims each frame.  Works best
                    combined with Normalize.
      Stabilize   — number of frames to average before detecting.  0 = off.
                    2-4 frames removes most flicker without blurring centroids.
      Min Area    — ignore regions smaller than this (px²). Type exact value.
      Max Area    — ignore regions larger than this (px²). Type exact value.
      Draw Mode   — Contours + Centroids, Centroids Only, or Contours Only.
      Dot Size    — radius of the centroid marker dot.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.norm_id    = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.auto_id    = dpg.generate_uuid()
        self.stab_id    = dpg.generate_uuid()
        self.min_a_id   = dpg.generate_uuid()
        self.max_a_id   = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.dot_id     = dpg.generate_uuid()
        self.count_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Contour Blob Tracker")
            dpg.add_checkbox(label="Normalize (fix shifting brightness)", tag=self.norm_id, default_value=True)
            dpg.add_slider_float(
                label="Threshold", default_value=0.2,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_checkbox(label="Auto Threshold (Otsu)", tag=self.auto_id)
            dpg.add_slider_int(
                label="Stabilize Frames", default_value=0,
                min_value=0, max_value=8,
                width=140, tag=self.stab_id
            )
            dpg.add_separator()
            dpg.add_input_int(
                label="Min Area", default_value=200,
                min_value=1, width=100, tag=self.min_a_id
            )
            dpg.add_input_int(
                label="Max Area", default_value=80000,
                min_value=1, width=100, tag=self.max_a_id
            )
            dpg.add_combo(
                ["Contours + Centroids", "Centroids Only", "Contours Only"],
                default_value="Contours + Centroids",
                width=160, tag=self.mode_id
            )
            dpg.add_slider_int(
                label="Dot Size", default_value=4,
                min_value=1, max_value=20,
                width=140, tag=self.dot_id
            )
            dpg.add_text("Found: 0", tag=self.count_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Annotated Out")

        # Internal state for temporal stabilisation
        self._mask_buffer = []

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        normalize = dpg.get_value(self.norm_id)
        auto      = dpg.get_value(self.auto_id)
        thresh    = dpg.get_value(self.thresh_id)
        stab      = dpg.get_value(self.stab_id)
        min_a     = dpg.get_value(self.min_a_id)
        max_a     = dpg.get_value(self.max_a_id)
        mode      = dpg.get_value(self.mode_id)
        dot_sz    = dpg.get_value(self.dot_id)

        gray = np.mean(input_image[:, :, :3], axis=2) if input_image.ndim == 3 else input_image

        # Normalize: stretch this frame's range to 0-1 so the threshold
        # means the same thing regardless of the accumulator's current brightness.
        if normalize:
            lo, hi = gray.min(), gray.max()
            if hi - lo > 1e-6:
                gray = (gray - lo) / (hi - lo)
            else:
                gray = np.zeros_like(gray)

        gray8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)

        # --- threshold ---
        if auto:
            # Otsu finds the optimal split automatically from the histogram
            _, binary = cv2.threshold(gray8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            binary = (gray8 > int(thresh * 255)).astype(np.uint8) * 255

        # --- temporal stabilisation ---
        # Average the float binary mask over stab frames; pixels that flicker
        # on/off drop below 0.5 and are excluded, stable rims stay above it.
        if stab > 0:
            self._mask_buffer.append(binary.astype(np.float32) / 255.0)
            if len(self._mask_buffer) > stab:
                self._mask_buffer.pop(0)
            avg = np.mean(self._mask_buffer, axis=0)
            binary = (avg >= 0.5).astype(np.uint8) * 255
        else:
            self._mask_buffer = []

        # --- find contours ---
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = (input_image[:, :, :3].copy() if input_image.ndim == 3
               else np.stack([input_image] * 3, axis=2).copy())

        found = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_a or area > max_a:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            found += 1

            if mode in ("Contours + Centroids", "Contours Only"):
                cv2.drawContours(out, [c], -1, (0.0, 1.0, 0.8), 1)
            if mode in ("Contours + Centroids", "Centroids Only"):
                cv2.circle(out, (cx, cy), dot_sz,     (1.0, 0.2, 0.0), -1)
                cv2.circle(out, (cx, cy), dot_sz + 1, (1.0, 1.0, 1.0),  1)

        dpg.set_value(self.count_id, f"Found: {found}")
        return out.astype(np.float32)


# --- TOOL 7: DISTANCE FIELD ---
class DistanceFieldNode(BaseNode):
    """
    Distance Field
    --------------
    Takes a binary (black & white) mask and outputs a gradient image where
    each pixel's brightness = its distance from the nearest white edge.
    Brighter = further inside a shape; black = on or outside the edge.

    This is very useful when sent to the point cloud: instead of a flat
    silhouette you get a domed or volumetric surface — the interior of
    each form rises up like a hill.

    PARAMETERS:
      Normalize     — rescale the output so the maximum distance = 1.0
                      (recommended — keeps output in 0–1 range).
      Invert        — flip so edges are bright and interiors are dark.
      Threshold     — binarize the input at this level before running
                      the transform (anything above → white).
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.norm_id    = dpg.generate_uuid()
        self.invert_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask In (B&W)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Distance Field")
            dpg.add_slider_float(label="Threshold", default_value=0.1, max_value=1.0, width=120, tag=self.thresh_id)
            dpg.add_checkbox(label="Normalize",  default_value=True,  tag=self.norm_id)
            dpg.add_checkbox(label="Invert",     default_value=False, tag=self.invert_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Distance Field Out")

    def process(self, input_image):
        import cv2
        if input_image is None:
            return None

        thresh  = dpg.get_value(self.thresh_id)
        do_norm = dpg.get_value(self.norm_id)
        invert  = dpg.get_value(self.invert_id)

        # Flatten to grayscale
        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2)
        else:
            gray = input_image

        # Binarize: pixels above threshold become white (255 for cv2)
        binary = (gray > thresh).astype(np.uint8) * 255

        # Distance transform: each white pixel gets its distance to nearest black pixel
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

        # Normalize to 0–1
        if do_norm:
            max_val = dist.max()
            if max_val > 0:
                dist = dist / max_val
        else:
            # Cap at 1 so it stays in range
            dist = np.clip(dist, 0, 1)

        if invert:
            dist = 1.0 - dist

        return dist.astype(np.float32)


# --- TOOL 8: INVERT ---
class InvertNode(BaseNode):
    """
    Invert
    ------
    Flips every pixel: bright becomes dark, dark becomes bright.
    Equivalent to 1.0 - image. Works on colour and grayscale alike.
    Quick way to flip edge maps (white edges on black → black edges on white)
    or prepare a mask for compositing.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Invert (1 - image)")

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Inverted Out")

    def process(self, input_image):
        if input_image is None:
            return None
        return np.clip(1.0 - input_image, 0.0, 1.0).astype(np.float32)


# --- TOOL 9: LEVELS / CONTRAST ---
class LevelsNode(BaseNode):
    """
    Levels
    ------
    Manual black point, white point, and gamma — like the Levels panel
    in Photoshop. Stretches or compresses the tonal range.

    BLACK POINT  — input values below this are crushed to 0. Raise it to
                   deepen shadows and clip out low-level noise.
    WHITE POINT  — input values above this are clipped to 1. Lower it to
                   brighten highlights and punch up detail.
    GAMMA        — midtone curve. > 1 brightens midtones, < 1 darkens them.

    Example workflow: after edge detection, raise Black Point to kill noise,
    lower White Point to max out edge brightness, then feed to an accumulator.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.black_id   = dpg.generate_uuid()
        self.white_id   = dpg.generate_uuid()
        self.gamma_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Levels")
            dpg.add_slider_float(label="Black Point", default_value=0.0,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.black_id)
            dpg.add_slider_float(label="White Point", default_value=1.0,
                                 min_value=0.0, max_value=1.0, width=130, tag=self.white_id)
            dpg.add_slider_float(label="Gamma",       default_value=1.0,
                                 min_value=0.1, max_value=4.0, width=130, tag=self.gamma_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Adjusted Out")

    def process(self, input_image):
        if input_image is None:
            return None

        black = dpg.get_value(self.black_id)
        white = dpg.get_value(self.white_id)
        gamma = dpg.get_value(self.gamma_id)

        # Avoid divide-by-zero if black == white
        span = white - black
        if span < 1e-6:
            span = 1e-6

        # Remap: stretch [black, white] → [0, 1]
        result = (input_image - black) / span
        result = np.clip(result, 0.0, 1.0)

        # Apply gamma curve
        if abs(gamma - 1.0) > 1e-4:
            result = np.power(result, 1.0 / gamma)

        return result.astype(np.float32)


# --- TOOL 10: BILATERAL FILTER ---
class BilateralFilterNode(BaseNode):
    """
    Bilateral Filter
    ----------------
    Smooths noise while keeping edges sharp — unlike a regular blur which
    softens everything equally.  It works by considering both the spatial
    distance between pixels AND how different their colors are.  Pixels
    that are nearby AND similar in color get averaged together; pixels
    across a hard edge are left alone.

    DIAMETER     — how large a neighbourhood to look at (pixels).
                   Larger = stronger smoothing but slower.  5-9 is typical.
    SIGMA COLOR  — how much color difference is allowed before a pixel is
                   excluded from the average.  High value = smoother across
                   more color variation; low value = only very similar colors
                   blend together.
    SIGMA SPACE  — how much spatial distance matters.  Higher = pixels further
                   away still influence the result.

    TIP: Great after edge detection or thresholding to clean up speckle inside
    blobs without softening the glowing rim.  Try Diameter 7, both Sigmas 50.
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.diam_id     = dpg.generate_uuid()
        self.sig_col_id  = dpg.generate_uuid()
        self.sig_spc_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Bilateral Filter")
            dpg.add_slider_int(
                label="Diameter",
                default_value=7,
                min_value=1, max_value=25,
                width=130, tag=self.diam_id
            )
            dpg.add_slider_float(
                label="Sigma Color",
                default_value=50.0,
                min_value=1.0, max_value=200.0,
                width=130, tag=self.sig_col_id
            )
            dpg.add_slider_float(
                label="Sigma Space",
                default_value=50.0,
                min_value=1.0, max_value=200.0,
                width=130, tag=self.sig_spc_id
            )

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Filtered Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        diameter  = dpg.get_value(self.diam_id)
        sig_color = dpg.get_value(self.sig_col_id)
        sig_space = dpg.get_value(self.sig_spc_id)

        # cv2.bilateralFilter expects uint8 in 0-255 range
        uint8 = (np.clip(input_image, 0.0, 1.0) * 255).astype(np.uint8)

        if uint8.ndim == 2:
            filtered = cv2.bilateralFilter(uint8, diameter, sig_color, sig_space)
        else:
            filtered = cv2.bilateralFilter(uint8, diameter, sig_color, sig_space)

        return (filtered.astype(np.float32) / 255.0)


class DownsampleNode(BaseNode):
    """
    Downsample
    ----------
    Shrinks the image for fast tuning — run at 1/4 or 1/8 size while
    dialling in accumulator settings, then bypass or remove this node
    for the final full-resolution batch run.

    The Bypass checkbox at the bottom lets you toggle it off without
    disconnecting anything — perfect for the tune-small / run-full workflow.

    SCALE — fraction of the original size.
      1/2  = half width and height
      1/4  = quarter (recommended starting point for tuning)
      1/8  = eighth — very fast, good for rough parameter exploration
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.scale_id  = dpg.generate_uuid()
        self.info_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Downsample")
            dpg.add_separator()
            dpg.add_combo(
                ["1/2", "1/4", "1/8"],
                default_value="1/4",
                label="Scale", width=80, tag=self.scale_id
            )
            dpg.add_text("Output: —", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Downsampled Out")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        scale_str = dpg.get_value(self.scale_id)
        divisor = int(scale_str.split("/")[1])   # "1/4" → 4

        new_w = max(1, w // divisor)
        new_h = max(1, h // divisor)

        dpg.set_value(self.info_id, f"Output: {new_w} x {new_h}")

        uint8 = (img * 255).astype(np.uint8)
        down  = cv2.resize(uint8, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return down.astype(np.float32) / 255.0


class UpscaleNode(BaseNode):
    """
    Upscale
    -------
    Enlarges the image using Lanczos resampling — a mathematically sharp
    method that preserves edge quality and gradients without inventing
    detail that wasn't there.

    Unlike AI upscalers, Lanczos does not hallucinate texture or sharpen
    based on what the image "should" look like.  It interpolates cleanly
    between existing pixels, making it ideal for abstract, edge-based, or
    accumulation composites where invented detail would be destructive.

    SCALE FACTOR — how much larger the output should be.
      2x  = doubles width and height (4x pixel count)
      3x  = triples (9x pixel count)
      4x  = quadruples (16x pixel count)

    OUTPUT SIZE shows the resulting resolution so you know what you're
    getting before you export.

    TIP: Place this node just before your Image Exporter. Running the
    full pipeline at 1080p and upscaling only at the end is much faster
    than processing at the larger size throughout.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.scale_id  = dpg.generate_uuid()
        self.info_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Upscale (Lanczos)")
            dpg.add_separator()
            dpg.add_combo(
                ["2x", "3x", "4x"],
                default_value="2x",
                label="Scale", width=80, tag=self.scale_id
            )
            dpg.add_text("Output: —", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Upscaled Out")

    def process(self, input_image):
        if input_image is None:
            return None

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        h, w = img.shape[:2]

        scale_str = dpg.get_value(self.scale_id)
        scale = int(scale_str[0])   # "2x" → 2

        new_w = w * scale
        new_h = h * scale

        dpg.set_value(self.info_id, f"Output: {new_w} x {new_h}")

        uint8 = (img * 255).astype(np.uint8)
        up    = cv2.resize(uint8, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        return up.astype(np.float32) / 255.0


class OuterShellNode(BaseNode):
    """
    Outer Shell
    -----------
    Designed to run AFTER an EdgeFinder node (Canny or Sobel mode).
    Takes a thin-edge image and grows a ring outward from each detected
    edge line by Shell Offset pixels.  Because the input is already thin
    lines, there is no flood-fill — the operation is fast and stable at
    any frame rate.

    HOW IT WORKS:
      1. Threshold the input to binary (picks up the bright edge lines).
      2. Close small gaps in edge lines (Gap Close).
      3. Dilate by Shell Offset pixels  → outer boundary.
      4. Dilate by (Shell Offset - 1)  → inner boundary.
      5. Subtract: the 1-pixel ring between them is the output.

    The result is a clean ring that sits Shell Offset pixels outside
    each detected edge — suitable for PLY export.

    RECOMMENDED PIPELINE:
      Image Sequence → EdgeFinder (Canny) → Outer Shell → PLY Exporter

    PARAMETERS:
      Threshold    — brightness cutoff to binarise the edge image.
                     Auto (Otsu) usually works; manual lets you fine-tune.
      Gap Close    — closes small breaks in detected edges before expanding.
                     Try 1–3 for typical Canny output.
      Shell Offset — how many pixels outward from the detected edge the
                     ring sits.  Higher = further from the surface.
      Show Binary  — shows the thresholded edge mask for debugging.
      Bypass       — pass input through unchanged.
    """

    def build_ui(self):
        self.input_id          = dpg.generate_uuid()
        self.output_id         = dpg.generate_uuid()
        self.auto_id           = dpg.generate_uuid()
        self.bias_id           = dpg.generate_uuid()
        self.thresh_id         = dpg.generate_uuid()
        self.thresh_display_id = dpg.generate_uuid()
        self.gap_id            = dpg.generate_uuid()
        self.thick_id          = dpg.generate_uuid()
        self.debug_id          = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edges In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Outer Shell")
            dpg.add_separator()
            dpg.add_checkbox(
                label="Auto Threshold (Otsu)", default_value=True,
                tag=self.auto_id
            )
            dpg.add_slider_float(
                label="Auto Bias", default_value=0.0,
                min_value=-0.3, max_value=0.3,
                width=140, tag=self.bias_id
            )
            dpg.add_slider_float(
                label="Manual Threshold", default_value=0.3,
                min_value=0.0, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_text("  ^ used only when Auto is off", color=[120, 120, 120, 200])
            dpg.add_text("active: —", tag=self.thresh_display_id, color=[180, 180, 80, 200])
            dpg.add_separator()
            dpg.add_slider_int(
                label="Gap Close", default_value=1,
                min_value=0, max_value=10,
                width=140, tag=self.gap_id
            )
            dpg.add_text("  ^ seals small edge breaks", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Shell Offset", default_value=4,
                min_value=1, max_value=40,
                width=140, tag=self.thick_id
            )
            dpg.add_checkbox(
                label="Show Binary (debug)", default_value=False,
                tag=self.debug_id
            )

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Outer Shell Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        auto      = dpg.get_value(self.auto_id)
        bias      = dpg.get_value(self.bias_id)
        thresh    = dpg.get_value(self.thresh_id)
        thickness = dpg.get_value(self.thick_id)
        debug     = dpg.get_value(self.debug_id)

        # --- 1. To grayscale ---
        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        gray = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img

        # --- 2. Threshold ---
        # Otsu finds the natural valley between dark background and bright
        # edge pixels — much better than a fixed value for edge images.
        if auto:
            gray8    = (gray * 255).astype(np.uint8)
            otsu_val, _ = cv2.threshold(gray8, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t = float(otsu_val / 255.0) + bias
            t = float(np.clip(t, 0.0, 1.0))
            dpg.set_value(self.thresh_display_id, f"auto: {t:.3f}")
        else:
            t = thresh
            dpg.set_value(self.thresh_display_id, f"manual: {t:.3f}")

        binary = (gray >= t).astype(np.uint8) * 255

        def make_kernel(r):
            return cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)
            )

        # --- 3. Close small gaps in edge lines ---
        gap = dpg.get_value(self.gap_id)
        if gap > 0:
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, make_kernel(gap))

        if debug:
            b = binary.astype(np.float32) / 255.0
            return np.dstack([b, b, b])

        # --- 4. Ring = dilate out minus dilate in ---
        shell_out = cv2.dilate(binary, make_kernel(thickness))
        shell_in  = cv2.dilate(binary, make_kernel(thickness - 1)) if thickness > 1 else binary
        outer     = cv2.subtract(shell_out, shell_in)

        ring = outer.astype(np.float32) / 255.0
        return np.dstack([ring, ring, ring])


class ContourSampleNode(BaseNode):
    """
    Contour Sampler
    ---------------
    Reduces the number of points on edge lines by walking along each detected
    contour and keeping one pixel every N arc-length pixels, instead of using
    a grid.

    WHY THIS IS BETTER THAN A GRID:
      A grid treats every cell equally — a diagonal line crossing a cell at 45°
      contributes one point, but a horizontal line crossing the same cell may
      contribute many.  Arc-length sampling respects the curve: every contour
      gets one point every N pixels of actual curve distance, regardless of angle.

    RECOMMENDED PIPELINE:
      EdgeFinder → Outer Shell → Contour Sampler → Image→Point Cloud → PLY Writer

    PARAMETERS:
      Threshold      — brightness cutoff to detect edge lines in the input.
      Sample Every   — keep one point every N pixels along each contour.
                       Low values = dense; high values = sparse.
                       8–20 is a good starting range.
      Min Length     — ignore contour fragments shorter than this many pixels.
                       Filters out specks and single-pixel noise.
      Point Count    — live readout: how many points survive after sampling.
      Bypass         — pass input through unchanged (all pixels kept).
    """

    def build_ui(self):
        self.input_id    = dpg.generate_uuid()
        self.output_id   = dpg.generate_uuid()
        self.thresh_id   = dpg.generate_uuid()
        self.interval_id = dpg.generate_uuid()
        self.minlen_id   = dpg.generate_uuid()
        self.count_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edges In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Contour Sampler")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Threshold", default_value=0.1,
                min_value=0.01, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_text("  ^ anything brighter = edge pixel", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Sample Every (px)", default_value=10,
                min_value=1, max_value=60,
                width=140, tag=self.interval_id
            )
            dpg.add_slider_int(
                label="Min Contour Length", default_value=20,
                min_value=1, max_value=200,
                width=140, tag=self.minlen_id
            )
            dpg.add_separator()
            dpg.add_text("Points: —", tag=self.count_id, color=[180, 220, 180, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Sampled Edges Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        # --- Grayscale + threshold ---
        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        gray = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img

        thresh   = dpg.get_value(self.thresh_id)
        interval = max(1, dpg.get_value(self.interval_id))
        min_len  = dpg.get_value(self.minlen_id)

        binary = (gray >= thresh).astype(np.uint8) * 255

        # --- Find contours ---
        # Pad with 1px black border before findContours so that pixels
        # touching the image edge (e.g. from Frame Cap) are properly
        # surrounded by background and get detected.  Subtract 1 from
        # all contour coordinates before drawing back onto the canvas.
        padded = np.pad(binary, 1, mode='constant', constant_values=0)
        contours, _ = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        # --- Arc-length sample onto blank canvas ---
        output = np.zeros_like(binary)
        h, w   = binary.shape
        total_pts = 0

        for cnt in contours:
            n = len(cnt)
            if n < min_len:
                continue
            # Take every `interval`-th point along the contour.
            # Subtract 1 to undo the padding offset, then clamp to canvas.
            indices = range(0, n, interval)
            for i in indices:
                x = int(cnt[i][0][0]) - 1
                y = int(cnt[i][0][1]) - 1
                if 0 <= x < w and 0 <= y < h:
                    output[y, x] = 255
                    total_pts += 1

        dpg.set_value(self.count_id, f"Points: {total_pts:,}")

        out = output.astype(np.float32) / 255.0
        return np.dstack([out, out, out])


class FrameCapNode(BaseNode):
    """
    Frame Cap
    ---------
    Adds a solid white border ring around the image before point cloud
    conversion.  When frames are stacked in Z over time, this border
    becomes four continuous vertical walls that enclose the point cloud
    volume.

    WHY THIS FIXES NORMALS:
      Surface reconstruction (Poisson, Ball-Pivot, etc.) estimates normals
      by looking at which side of a surface has more nearby points.  Bubble
      interiors and exteriors look ambiguous — the algorithm can't tell
      which way normals should point.  The border walls give it a clear
      "outside" reference: every bubble surface's outward normal points
      toward the nearest wall, not into the interior void.

    OPTIONAL CAPS:
      Checking "Top & Bottom Caps" adds a full white frame at Z=0 and Z=max
      (i.e. the first and last frames of the sequence will have fully filled
      borders).  Enable this on just the first and last batch frames by
      pairing with an edge-only pass — or simply leave it off and rely on
      the four walls alone, which is usually sufficient.

    PIPELINE POSITION:
      Place this node BEFORE Contour Sampler so the border ring gets
      arc-length sampled at the same density as your edge lines.

      EdgeFinder → Outer Shell → Frame Cap → Contour Sampler
                                             → Image→PointCloud → PLY Writer

    PARAMETERS:
      Border Width  — thickness of the white border ring in pixels.
                      2–5 is usually enough. Thicker = more border points
                      per frame but also more weight in the reconstruction.
      Bypass        — removes the border (pass-through) for comparison.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.width_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Frame Cap")
            dpg.add_separator()
            dpg.add_slider_int(
                label="Border Width", default_value=3,
                min_value=1, max_value=30,
                width=140, tag=self.width_id
            )
            dpg.add_text("  ^ px of solid white at each edge", color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Capped Image Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        img = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        out = img.copy()

        w = dpg.get_value(self.width_id)

        # Paint a solid white ring at all four edges.
        # The ring pixels become points in the point cloud; as frames stack
        # in Z they form four continuous vertical walls enclosing the volume.
        out[:w,  :]  = 1.0   # top
        out[-w:, :]  = 1.0   # bottom
        out[:,  :w]  = 1.0   # left
        out[:, -w:]  = 1.0   # right

        return out


class ShapeFillNode(BaseNode):
    """
    Shape Fill
    ----------
    Converts edge rings (Canny/Sobel/EdgeFinder output) into solid filled
    discs — one solid shape per closed bubble ring.

    WHY THIS HELPS NORMALS:
      Thin edge rings produce hollow cylinders in the 3D point stack.
      Surface reconstruction sees two concentric surfaces and can flip
      normals inward or outward unpredictably.  Solid filled discs produce
      solid cylinders — a compact volume with a clear exterior face.
      Normal estimation becomes unambiguous: normals point away from the
      cylinder axis, outward through the nearest surface.

    HOW IT WORKS:
      1. Threshold the edge image to binary.
      2. Close small gaps in edge rings (Gap Close) so loops are sealed.
      3. Pad image with a 1-pixel black border (guarantees flood-fill seed
         is always in the background, never inside a bubble).
      4. Flood-fill from the border → labels everything reachable from
         outside as "exterior".
      5. Invert → interior holes become solid white.
      6. Combine holes + original edge rings → solid filled discs.

    WHY IT WORKS WITH EDGE INPUT (but not blob input):
      Canny/Sobel preserves real black gaps between adjacent bubbles.
      Those gaps let the flood fill correctly separate neighbouring discs.
      The old blob-based approach merged bubbles because blobs had no gaps.

    PARAMETERS:
      Threshold   — brightness cutoff to binarise the edge image.
      Gap Close   — morphological close radius to seal tiny breaks in rings.
                    Start at 1–3 for typical Canny output.
      Debug Fill  — shows the flood-filled exterior mask for inspection.
      Bypass      — pass input through unchanged.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.thresh_id = dpg.generate_uuid()
        self.gap_id    = dpg.generate_uuid()
        self.debug_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edges In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Shape Fill")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Threshold", default_value=0.1,
                min_value=0.01, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_text("  ^ pick up edge lines from input", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Gap Close", default_value=2,
                min_value=0, max_value=10,
                width=140, tag=self.gap_id
            )
            dpg.add_text("  ^ seals small breaks in rings", color=[120, 120, 120, 200])
            dpg.add_checkbox(
                label="Debug: show exterior fill", default_value=False,
                tag=self.debug_id
            )

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Solid Shapes Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        # --- 1. Grayscale + threshold ---
        img  = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        gray = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img

        thresh = dpg.get_value(self.thresh_id)
        binary = (gray >= thresh).astype(np.uint8) * 255

        # --- 2. Close small gaps in edge rings ---
        gap = dpg.get_value(self.gap_id)
        if gap > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

        # --- 3. Flood-fill the exterior from the image border ---
        # Pad with 1 black pixel so the seed (0,0) is guaranteed to be
        # background even if a bubble touches the corner.
        padded     = np.pad(binary, 1, mode='constant', constant_values=0)
        inv        = cv2.bitwise_not(padded)          # 255 = background, 0 = edge
        flood_mask = np.zeros(
            (padded.shape[0] + 2, padded.shape[1] + 2), dtype=np.uint8
        )
        cv2.floodFill(inv, flood_mask, (0, 0), 0)     # exterior → 0
        exterior = inv[1:-1, 1:-1]                    # strip padding back off

        if dpg.get_value(self.debug_id):
            e = exterior.astype(np.float32) / 255.0
            return np.dstack([e, e, e])

        # --- 4. Interior holes + original edges = solid discs ---
        # exterior is now 255 only where flood couldn't reach = bubble interiors
        solid = cv2.bitwise_or(binary, exterior)

        out = solid.astype(np.float32) / 255.0
        return np.dstack([out, out, out])


class PingPongNode(BaseNode):
    """
    Ping-Pong Fill
    --------------
    Separates inside from outside using the even-odd rule:
      - Cross 1 edge ring  → you are INSIDE  (odd count)
      - Cross 2 edge rings → back OUTSIDE     (even count)

    HOW IT WORKS:
      CLOSE (radius C): expands bright pixels inward across dark gaps.
        One close with radius ≥ half the bubble interior fills each ring
        into a solid disc.  Think of it as "crossing one boundary."

      OPEN (radius O): erodes then re-dilates the closed result.
        Removes anything that wasn't substantial enough to survive both
        passes — thin spurs, isolated specks, and noise vanish.

      The Invert toggle flips which parity you keep: unchecked = the
      closed/filled regions (interiors captured); checked = everything
      NOT captured (the exterior space between bubbles).  Comparing the
      two outputs side-by-side tells you immediately which side the
      algorithm is treating as inside.

    TUNING GUIDE:
      Close Radius — set roughly to half the interior diameter of a
                     typical bubble.  If bubbles don't fill, increase.
                     If separate bubbles merge, decrease.
      Open Radius  — usually equal to or slightly smaller than Close.
                     Removes edge noise without shrinking real shapes.
      Invert       — flip between the two parities to check correctness.

    PIPELINE:
      EdgeFinder → Ping-Pong Fill → Frame Cap → Image→PointCloud → PLY
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.thresh_id = dpg.generate_uuid()
        self.close_id  = dpg.generate_uuid()
        self.open_id   = dpg.generate_uuid()
        self.invert_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edges In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Ping-Pong Fill")
            dpg.add_separator()
            dpg.add_slider_float(
                label="Threshold", default_value=0.1,
                min_value=0.01, max_value=1.0,
                width=140, tag=self.thresh_id
            )
            dpg.add_slider_int(
                label="Close Radius", default_value=12,
                min_value=1, max_value=80,
                width=140, tag=self.close_id
            )
            dpg.add_text("  ^ fill bubble interiors", color=[120, 120, 120, 200])
            dpg.add_slider_int(
                label="Open Radius", default_value=10,
                min_value=0, max_value=80,
                width=140, tag=self.open_id
            )
            dpg.add_text("  ^ remove noise/thin spurs", color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_checkbox(
                label="Invert (flip parity)", default_value=False,
                tag=self.invert_id
            )
            dpg.add_text("  ^ toggle to check inside/outside", color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Filled Out")

    def process(self, input_image):
        if input_image is None:
            return None

        if self.is_bypassed():
            return input_image

        img  = np.clip(input_image, 0.0, 1.0).astype(np.float32)
        gray = np.mean(img[:, :, :3], axis=2) if img.ndim == 3 else img

        thresh = dpg.get_value(self.thresh_id)
        binary = (gray >= thresh).astype(np.uint8) * 255

        def ellipse(r):
            return cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)
            )

        # --- CLOSE: fills ring interiors (crossing one boundary = inside) ---
        cr = dpg.get_value(self.close_id)
        result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ellipse(cr))

        # --- OPEN: removes features that don't survive both passes ---
        # (crossing back out again = outside; only stable filled regions kept)
        op = dpg.get_value(self.open_id)
        if op > 0:
            result = cv2.morphologyEx(result, cv2.MORPH_OPEN, ellipse(op))

        # --- Invert: flip parity to inspect / capture the other side ---
        if dpg.get_value(self.invert_id):
            result = cv2.bitwise_not(result)

        out = result.astype(np.float32) / 255.0
        return np.dstack([out, out, out])