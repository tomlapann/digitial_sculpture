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

        mode     = dpg.get_value(self.mode_id)
        strength = dpg.get_value(self.iter_id)
        if mode is None or strength is None:
            return input_image

        kernel    = np.ones((3,3), np.uint8)
        img_uint8 = (input_image * 255).astype(np.uint8)
        result    = img_uint8  # default: pass through unchanged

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
      Auto (mean-based) — threshold is the average brightness + Bias Offset.
                          Works well for simple footage but can fail on
                          soft/blurred inputs (see Otsu below).
      Hard Cutoff       — you set the exact threshold with the Cutoff slider.
                          Most predictable; use when you know the value range.
      Otsu (adaptive)   — OpenCV finds the best threshold automatically by
                          looking at the histogram and finding the valley
                          between the dark and bright populations.
                          Best choice after a Guided Filter: handles soft
                          gradients and shifted brightness automatically.
      Percentile        — keeps the top N% of brightest pixels white.
                          e.g. 80 = only the top 20% pass through.

    BIAS OFFSET — shifts the auto/Otsu threshold up or down (-0.5 to +0.5).
    CUTOFF      — manual threshold level (0 = all white, 1 = all black).
    PERCENTILE  — e.g. 80 means "pixels above the 80th percentile = white."
    """
    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.bias_id    = dpg.generate_uuid()
        self.cutoff_id  = dpg.generate_uuid()
        self.pct_id     = dpg.generate_uuid()
        self.bias_grp_id = dpg.generate_uuid()
        self.hard_grp_id = dpg.generate_uuid()
        self.pct_grp_id  = dpg.generate_uuid()
        self.info_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Raw Image")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_combo(
                ["Auto (mean-based)", "Hard Cutoff", "Otsu (adaptive)", "Percentile"],
                default_value="Auto (mean-based)",
                label="Mode",
                width=160, tag=self.mode_id,
                callback=self._on_mode_change
            )
            with dpg.group(tag=self.bias_grp_id):
                dpg.add_slider_float(
                    label="Bias Offset",
                    default_value=0.0, min_value=-0.5, max_value=0.5,
                    width=130, tag=self.bias_id
                )
                dpg.add_text("  ^ nudge threshold up/down",
                             color=[120, 120, 120, 200])
            with dpg.group(tag=self.hard_grp_id, show=False):
                dpg.add_slider_float(
                    label="Cutoff",
                    default_value=0.5, min_value=0.0, max_value=1.0,
                    width=130, tag=self.cutoff_id
                )
            with dpg.group(tag=self.pct_grp_id, show=False):
                dpg.add_slider_float(
                    label="Percentile",
                    default_value=80.0, min_value=1.0, max_value=99.0,
                    width=130, tag=self.pct_id
                )
                dpg.add_text("  ^ e.g. 80 = top 20% stay white",
                             color=[120, 120, 120, 200])
            dpg.add_text("Limit: ---", tag=self.info_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Corrected Mask")

    def _on_mode_change(self, sender, value):
        dpg.configure_item(self.bias_grp_id, show=(value in ("Auto (mean-based)", "Otsu (adaptive)")))
        dpg.configure_item(self.hard_grp_id, show=(value == "Hard Cutoff"))
        dpg.configure_item(self.pct_grp_id,  show=(value == "Percentile"))

    def process(self, input_image):
        if input_image is None: return None
        if self.is_bypassed(): return input_image

        if len(input_image.shape) == 3:
            grayscale = np.mean(input_image[:, :, :3], axis=2).astype(np.float32)
        else:
            grayscale = input_image.astype(np.float32)

        mode = dpg.get_value(self.mode_id)
        bias = float(dpg.get_value(self.bias_id))

        if mode == "Hard Cutoff":
            limit = float(dpg.get_value(self.cutoff_id))

        elif mode == "Otsu (adaptive)":
            # Convert to uint8 for OpenCV's Otsu, then normalise back to [0,1]
            g8 = np.clip(grayscale * 255, 0, 255).astype(np.uint8)
            otsu_val, _ = cv2.threshold(g8, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            limit = float(otsu_val) / 255.0 + bias

        elif mode == "Percentile":
            pct   = float(dpg.get_value(self.pct_id))
            limit = float(np.percentile(grayscale, pct))

        else:
            # Auto (mean-based)
            limit = float(np.mean(grayscale)) + bias

        limit = float(np.clip(limit, 0.0, 1.0))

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
    Blends each incoming frame with a fading memory of recent frames.
    The Blend Mode controls HOW the current frame combines with memory —
    each mode creates a completely different kind of trail.

    GHOST FRAMES — how long memory persists (0 = off, 15 = very long).
      decay = frames / (frames + 1)

    BLEND MODES:
      Blend (Linear)   — weighted average: smooth motion blur trail.
                         output = new*(1-d) + mem*d
      Max (Lighten)    — brightest pixel wins over time. Light edges
                         accumulate; dark areas fade. Great for building
                         up bright streaks from motion.
      Min (Darken)     — darkest pixel wins over time. Darkness persists,
                         bright areas erode. Good for shadow trails.
      Screen           — like Max but exponential: bright halos build up
                         fast. Creates glowing smear trails.
      Multiply         — frames multiply together: only areas that are
                         bright in EVERY frame stay bright. Moving light
                         leaves a darkening smear, static dark areas
                         stay dark. Compounding shadow effect.
      Add (Burn-in)    — light accumulates hard: moving bright areas
                         saturate to white quickly. Fast burn-in.
      Difference       — memory holds the delta between frames. Moving
                         areas stay bright, static areas fade to black.
                         Trails show WHERE motion happened, not just what.

    FREEZE TRAIL — holds the ghost frozen, stops updating.
    RESET MEMORY — clears all memory and starts fresh.
    """
    _MODES = [
        "Blend (Linear)",
        "Max (Lighten)",
        "Min (Darken)",
        "Screen",
        "Multiply",
        "Add (Burn-in)",
        "Difference",
    ]

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()
        self.factor_id = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()
        self.reset_id  = dpg.generate_uuid()
        self.freeze_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Video Stream")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Time Ghost")
            dpg.add_combo(self._MODES, label="Blend Mode",
                          default_value="Blend (Linear)",
                          width=150, tag=self.mode_id)
            dpg.add_slider_int(label="Ghost Frames",
                               default_value=3,
                               min_value=0, max_value=30,
                               width=130, tag=self.factor_id)
            dpg.add_checkbox(label="Freeze Trail", tag=self.freeze_id)
            dpg.add_button(label="Reset Memory", callback=self.reset_memory, tag=self.reset_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Ghost Out")

        self.last_frame  = None
        self._prev_frame = None  # used by Difference mode

    def reset_memory(self):
        self.last_frame  = None
        self._prev_frame = None

    def process(self, input_image):
        if input_image is None: return None
        if self.is_bypassed(): return input_image

        is_frozen = dpg.get_value(self.freeze_id)
        frames    = int(dpg.get_value(self.factor_id))
        mode      = dpg.get_value(self.mode_id)

        new = np.clip(input_image.astype(np.float32), 0.0, 1.0)

        # Pass-through: keep last_frame current so switching to >0 doesn't snap.
        if frames == 0:
            self.last_frame  = new.copy()
            self._prev_frame = new.copy()
            return new

        if is_frozen and self.last_frame is not None:
            return self.last_frame

        # Only blend on real frame advances — not on slider-drag refreshes.
        if not BaseNode._advancing:
            return self.last_frame if self.last_frame is not None else new

        # Shape mismatch — clear stale memory
        if self.last_frame is not None and self.last_frame.shape != new.shape:
            self.last_frame  = None
            self._prev_frame = None

        # First frame — seed memory
        if self.last_frame is None:
            self.last_frame  = new.copy()
            self._prev_frame = new.copy()
            return new

        d   = frames / (frames + 1.0)  # persistence: 0 = none, →1 = long
        mem = self.last_frame

        if mode == "Max (Lighten)":
            # Brightest pixel wins; memory fades so old bright frames erode
            blended = np.maximum(new, mem * d)

        elif mode == "Min (Darken)":
            # Darkest pixel wins; memory fades toward white (neutral for min)
            faded   = mem * d + (1.0 - d)   # fade memory toward 1.0 (white)
            blended = np.minimum(new, faded)

        elif mode == "Screen":
            # Additive light: 1-(1-new)*(1-mem*d)
            faded   = mem * d
            blended = 1.0 - (1.0 - new) * (1.0 - faded)

        elif mode == "Multiply":
            # Memory drifts toward 1.0 (neutral) as it decays
            faded   = mem * d + (1.0 - d)   # fade toward 1 (white = neutral)
            blended = new * faded

        elif mode == "Add (Burn-in)":
            blended = np.clip(new + mem * d, 0.0, 1.0)

        elif mode == "Difference":
            # Compare current frame to the PREVIOUS raw frame (not memory)
            prev    = self._prev_frame if self._prev_frame is not None else new
            diff    = np.abs(new - prev)
            # Add the diff to a fading trail buffer
            blended = np.clip(diff + mem * d, 0.0, 1.0)
            self._prev_frame = new.copy()

        else:  # Blend (Linear)
            blended = new * (1.0 - d) + mem * d

        self.last_frame = np.clip(blended, 0.0, 1.0).astype(np.float32)
        return self.last_frame
    # --- TOOL 4: EDGE DETECTION (The All-in-One) ---
# --- TOOL 4: EDGE DETECTION (Crash-Proof) ---
class EdgeFinderNode(BaseNode):
    """
    Edge Engine
    -----------
    Detects edges and boundaries in an image.  Each mode has its own
    dedicated controls — switch modes to see the relevant parameters.

    MODES:
      Canny          — thin binary edges.  Best general-purpose edge finder.
                       Auto Threshold removes the need to tune thresholds
                       manually.  Gap Close stitches broken edge lines.
      Sobel          — soft gradient map (full-range normalised).  Great for
                       accumulation — every slope is visible.
      Color Variation — Sobel per R/G/B channel; catches hue edges at equal
                        brightness.
      Laplacian      — detects rapid brightness changes; very texture-sensitive.
      Morph Gradient — dilate minus erode: bold silhouette outline.
                       Radius and Iterations have their own direct sliders.
      Neighbor Vote  — custom Laplacian variant with noise-floor control.
      Median Blur    — noise smoother (not an edge finder; useful in chains).

    PRE-BLUR PASSES — Gaussian blur applied before detection.  Reduces sensor
                      noise.  Start at 0; add 1-2 for noisy footage.
    """

    _MODES = [
        "Canny (Clean Lines)",
        "Sobel (Gradients)",
        "Color Variation",
        "Laplacian (Roughness)",
        "Morph Gradient (Outline)",
        "Neighbor Vote",
        "Median Blur (Smooth)",
    ]

    def build_ui(self):
        self.input_id        = dpg.generate_uuid()
        self.output_id       = dpg.generate_uuid()
        self.mode_id         = dpg.generate_uuid()
        self.blur_passes_id  = dpg.generate_uuid()

        # Canny-specific
        self.canny_group_id        = dpg.generate_uuid()
        self.canny_low_id          = dpg.generate_uuid()
        self.canny_high_id         = dpg.generate_uuid()
        self.canny_aperture_id     = dpg.generate_uuid()
        self.canny_auto_id         = dpg.generate_uuid()
        self.canny_gap_id          = dpg.generate_uuid()
        self.canny_sensitivity_id  = dpg.generate_uuid()
        self.canny_manual_group_id = dpg.generate_uuid()
        self.canny_info_id         = dpg.generate_uuid()
        self.canny_pct_mode_id     = dpg.generate_uuid()
        self.canny_abs_group_id    = dpg.generate_uuid()
        self.canny_pct_group_id    = dpg.generate_uuid()
        self.canny_low_pct_id      = dpg.generate_uuid()
        self.canny_high_pct_id     = dpg.generate_uuid()

        # Kernel-based (Sobel / Color Variation / Laplacian)
        self.kernel_group_id  = dpg.generate_uuid()
        self.kernel_size_id   = dpg.generate_uuid()

        # Morph Gradient
        self.morph_group_id   = dpg.generate_uuid()
        self.morph_radius_id  = dpg.generate_uuid()
        self.morph_iters_id   = dpg.generate_uuid()

        # Neighbor Vote
        self.vote_group_id    = dpg.generate_uuid()
        self.vote_floor_id    = dpg.generate_uuid()
        self.vote_center_id   = dpg.generate_uuid()

        # Median Blur
        self.median_group_id  = dpg.generate_uuid()
        self.median_k_id      = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Edge Engine")
            dpg.add_combo(self._MODES, label="Mode",
                          default_value="Canny (Clean Lines)",
                          width=170, tag=self.mode_id)
            dpg.add_separator()

            # --- Canny group ---
            with dpg.group(tag=self.canny_group_id):
                dpg.add_checkbox(label="Auto Threshold (median-based)",
                                 default_value=True, tag=self.canny_auto_id,
                                 callback=self._on_auto_toggle)
                # Auto mode: sensitivity dial (shown when auto is on)
                dpg.add_slider_float(label="Sensitivity", default_value=0.15,
                                     min_value=0.0, max_value=1.0, width=150,
                                     tag=self.canny_sensitivity_id)
                dpg.add_text("  0=few clean edges  1=find everything",
                             color=[120, 120, 120, 200])
                dpg.add_text("  low:--  high:--", tag=self.canny_info_id,
                             color=[120, 120, 120, 200])
                # Manual controls (hidden when auto is on)
                with dpg.group(tag=self.canny_manual_group_id, show=False):
                    dpg.add_checkbox(label="Percentile Mode",
                                     default_value=False, tag=self.canny_pct_mode_id,
                                     callback=self._on_pct_toggle)
                    # Absolute sub-group (default)
                    with dpg.group(tag=self.canny_abs_group_id):
                        dpg.add_slider_int(label="Low Threshold",  default_value=100,
                                           min_value=0, max_value=2000, width=150,
                                           tag=self.canny_low_id)
                        dpg.add_slider_int(label="High Threshold", default_value=400,
                                           min_value=0, max_value=2000, width=150,
                                           tag=self.canny_high_id)
                        dpg.add_text("  3x3 range ≈0-1400, 5x5/7x7 higher",
                                     color=[120, 120, 120, 200])
                    # Percentile sub-group (hidden by default)
                    with dpg.group(tag=self.canny_pct_group_id, show=False):
                        dpg.add_slider_int(label="High Percentile", default_value=80,
                                           min_value=50, max_value=99, width=150,
                                           tag=self.canny_high_pct_id)
                        dpg.add_slider_int(label="Low Percentile",  default_value=40,
                                           min_value=0,  max_value=90, width=150,
                                           tag=self.canny_low_pct_id)
                        dpg.add_text("  High%: only top N% of gradients fire\n"
                                     "  Low%:  weak edges linked to strong\n"
                                     "  Works the same on any contrast level",
                                     color=[120, 120, 120, 200])
                dpg.add_combo(["3×3", "5×5", "7×7"], default_value="3×3",
                              label="Aperture", width=70, tag=self.canny_aperture_id)
                dpg.add_slider_int(label="Gap Close (px)", default_value=0,
                                   min_value=0, max_value=20, width=150,
                                   tag=self.canny_gap_id)
                dpg.add_text("  ^ stitches broken edge lines",
                             color=[120, 120, 120, 200])

            # --- Kernel group (Sobel / Color Var / Laplacian) ---
            with dpg.group(tag=self.kernel_group_id, show=False):
                dpg.add_combo(["3×3", "5×5", "7×7"], default_value="3×3",
                              label="Kernel", width=70, tag=self.kernel_size_id)
                dpg.add_text("  3×3 = fine detail\n  7×7 = coarser, less noise",
                             color=[120, 120, 120, 200])

            # --- Morph Gradient group ---
            with dpg.group(tag=self.morph_group_id, show=False):
                dpg.add_slider_int(label="Radius (px)", default_value=2,
                                   min_value=1, max_value=20, width=150,
                                   tag=self.morph_radius_id)
                dpg.add_slider_int(label="Iterations",  default_value=1,
                                   min_value=1, max_value=10, width=150,
                                   tag=self.morph_iters_id)
                dpg.add_text("  Radius 1-3 = thin outline\n  Radius 6+ = thick band",
                             color=[120, 120, 120, 200])

            # --- Neighbor Vote group ---
            with dpg.group(tag=self.vote_group_id, show=False):
                dpg.add_slider_int(label="Noise Floor",    default_value=15,
                                   min_value=0, max_value=100, width=150,
                                   tag=self.vote_floor_id)
                dpg.add_slider_int(label="Center Weight",  default_value=8,
                                   min_value=1, max_value=16, width=150,
                                   tag=self.vote_center_id)

            # --- Median Blur group ---
            with dpg.group(tag=self.median_group_id, show=False):
                dpg.add_slider_int(label="Kernel Size", default_value=5,
                                   min_value=3, max_value=31, width=150,
                                   tag=self.median_k_id)
                dpg.add_text("  Must be odd — node auto-corrects",
                             color=[120, 120, 120, 200])

            dpg.add_separator()
            dpg.add_slider_int(label="Pre-Blur Passes", default_value=0,
                               min_value=0, max_value=8, width=150,
                               tag=self.blur_passes_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Edges Out")

    def _on_mode_change(self):
        """Show only the parameter group relevant to the current mode."""
        mode = dpg.get_value(self.mode_id)
        mode_to_group = {
            "Canny (Clean Lines)":     self.canny_group_id,
            "Sobel (Gradients)":       self.kernel_group_id,
            "Color Variation":         self.kernel_group_id,
            "Laplacian (Roughness)":   self.kernel_group_id,
            "Morph Gradient (Outline)": self.morph_group_id,
            "Neighbor Vote":           self.vote_group_id,
            "Median Blur (Smooth)":    self.median_group_id,
        }
        active = mode_to_group.get(mode, self.canny_group_id)
        for g in set(mode_to_group.values()):
            dpg.configure_item(g, show=(g == active))

    def _on_auto_toggle(self, sender, value):
        """Show sensitivity (auto) or manual low/high sliders."""
        is_auto = bool(value)
        dpg.configure_item(self.canny_sensitivity_id,  show=is_auto)
        dpg.configure_item(self.canny_info_id,         show=is_auto)
        dpg.configure_item(self.canny_manual_group_id, show=not is_auto)

    def _on_pct_toggle(self, sender, value):
        """Switch manual mode between absolute and percentile sub-groups."""
        use_pct = bool(value)
        dpg.configure_item(self.canny_abs_group_id, show=not use_pct)
        dpg.configure_item(self.canny_pct_group_id, show=use_pct)

    @staticmethod
    def _sobel_mag_k(ch, ksize=3):
        sx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=ksize)
        sy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=ksize)
        return cv2.magnitude(sx, sy)

    @staticmethod
    def _full_normalize(mag_f64):
        mx = mag_f64.max()
        if mx > 0:
            return (mag_f64 / mx * 255.0).astype(np.uint8)
        return mag_f64.astype(np.uint8)

    @staticmethod
    def _ksize_str_to_int(s):
        return {"3×3": 3, "5×5": 5, "7×7": 7}.get(s, 3)

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        try:
            mode  = dpg.get_value(self.mode_id)
            img   = np.clip(input_image, 0.0, 1.0).astype(np.float32)
            img_u = (img * 255).astype(np.uint8)

            blur_passes = int(dpg.get_value(self.blur_passes_id))
            for _ in range(blur_passes):
                img_u = cv2.GaussianBlur(img_u, (3, 3), 0)

            gray = cv2.cvtColor(img_u, cv2.COLOR_RGB2GRAY) if img_u.ndim == 3 else img_u

            result = None

            if mode == "Canny (Clean Lines)":
                aperture = self._ksize_str_to_int(dpg.get_value(self.canny_aperture_id))
                auto = dpg.get_value(self.canny_auto_id)
                if auto:
                    sensitivity = float(dpg.get_value(self.canny_sensitivity_id))
                    # Compute actual gradient magnitudes for this aperture.
                    # Using gradient percentiles instead of pixel brightness means
                    # thresholds scale automatically — 5x5/7x7 apertures produce
                    # larger gradients but the percentile stays meaningful.
                    Gx  = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=aperture)
                    Gy  = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=aperture)
                    mag = np.sqrt(Gx**2 + Gy**2)
                    # sensitivity 0→1 maps to 95th→10th percentile of gradients:
                    # low sensitivity = very high percentile = only sharpest edges
                    # high sensitivity = low percentile = catches nearly everything
                    p    = 95.0 - sensitivity * 85.0
                    high = float(np.percentile(mag, p))
                    # Floor: at least 6% of the image's strongest gradient.
                    # Without this, flat/noisy images get near-zero thresholds
                    # and every pixel fires as an edge.
                    high = max(high, mag.max() * 0.06)
                    low  = max(1.0, high * 0.33)
                    low, high = int(low), int(high)
                    try:
                        dpg.set_value(self.canny_info_id, f"  low:{low}  high:{high}")
                    except: pass
                else:
                    pct_mode = dpg.get_value(self.canny_pct_mode_id)
                    if pct_mode:
                        # Percentile mode: compute gradients, use slider as %
                        Gx  = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=aperture)
                        Gy  = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=aperture)
                        mag = np.sqrt(Gx**2 + Gy**2)
                        p_h = float(dpg.get_value(self.canny_high_pct_id))
                        p_l = float(dpg.get_value(self.canny_low_pct_id))
                        high = max(float(np.percentile(mag, p_h)), mag.max() * 0.06, 1.0)
                        low  = max(1.0, min(float(np.percentile(mag, p_l)), high - 1))
                        low, high = int(low), int(high)
                    else:
                        low  = int(dpg.get_value(self.canny_low_id))
                        high = int(dpg.get_value(self.canny_high_id))
                        low, high = min(low, high), max(low, high)
                        if low == high:
                            high = low + 1
                    try:
                        dpg.set_value(self.canny_info_id, f"  low:{low}  high:{high}")
                    except: pass

                result = cv2.Canny(gray, low, high,
                                   apertureSize=aperture, L2gradient=True)

                gap = int(dpg.get_value(self.canny_gap_id))
                if gap > 0:
                    k      = 2 * gap + 1
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)

            elif mode in ("Sobel (Gradients)", "Color Variation", "Laplacian (Roughness)"):
                ksize = self._ksize_str_to_int(dpg.get_value(self.kernel_size_id))

                if mode == "Sobel (Gradients)":
                    mag    = self._sobel_mag_k(gray.astype(np.float64), ksize)
                    result = self._full_normalize(mag)

                elif mode == "Color Variation":
                    if img_u.ndim == 3:
                        ch_mags = [self._sobel_mag_k(img_u[:, :, c].astype(np.float64), ksize)
                                   for c in range(3)]
                        mag = np.max(np.stack(ch_mags, axis=2), axis=2)
                    else:
                        mag = self._sobel_mag_k(gray.astype(np.float64), ksize)
                    result = self._full_normalize(mag)

                elif mode == "Laplacian (Roughness)":
                    lap    = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
                    result = self._full_normalize(np.abs(lap))

            elif mode == "Morph Gradient (Outline)":
                radius = int(dpg.get_value(self.morph_radius_id))
                iters  = int(dpg.get_value(self.morph_iters_id))
                k      = 2 * radius + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                result = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel,
                                          iterations=iters)

            elif mode == "Neighbor Vote":
                g      = gray.astype(np.float32)
                offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
                nsum   = sum(np.roll(np.roll(g, dy, 0), dx, 1) for dy, dx in offsets)
                cw     = float(max(1, int(dpg.get_value(self.vote_center_id))))
                floor  = float(int(dpg.get_value(self.vote_floor_id)))
                lap    = np.abs(g * cw - nsum)
                lap    = np.clip(lap - floor, 0, None)
                mx     = lap.max()
                result = (lap / mx * 255).astype(np.uint8) if mx > 0 else lap.astype(np.uint8)

            elif mode == "Median Blur (Smooth)":
                k = int(dpg.get_value(self.median_k_id))
                k = k if k % 2 == 1 else k + 1   # enforce odd
                k = max(3, k)
                result = cv2.medianBlur(gray, k)

            if result is None:
                return input_image

            out = result.astype(np.float32) / 255.0
            if out.ndim == 2:
                out = np.dstack((out, out, out))
            return out

        except Exception as e:
            print(f"EDGE NODE ERROR: {e}")
            import traceback; traceback.print_exc()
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


# --- MASK BORDER (neighbour-check boundary trace) ---
class MaskBorderNode(BaseNode):
    """
    Mask Border
    -----------
    The simplest possible edge finder for B&W masks: for every white pixel,
    check its neighbours — if any neighbour is black, that pixel is a border.
    Much more reliable than Canny on clean masks because it needs no gradient
    tuning and always gives you a crisp 1-pixel (or N-pixel) outline.

    HOW IT WORKS:
      Inner  — keeps only the white pixels that touch a black neighbour.
               Hollows out the white region; the ring sits just inside the
               white shape.
      Outer  — keeps only the black pixels that touch a white neighbour.
               The ring sits just outside the white shape.
      Both   — Inner + Outer: a ring centred exactly on the boundary.

    PARAMETERS:
      Threshold  — binarises the input (anything above = white).
      Thickness  — how many pixels wide the border ring is.
      Edge Type  — Inner / Outer / Both (see above).
      Invert     — swap white and black in the output.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.thresh_id  = dpg.generate_uuid()
        self.thick_id   = dpg.generate_uuid()
        self.edge_id    = dpg.generate_uuid()
        self.invert_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Mask In (B&W)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Mask Border")
            dpg.add_combo(["Inner", "Outer", "Both"],
                          label="Edge Type", default_value="Inner",
                          width=100, tag=self.edge_id)
            dpg.add_text("  Inner: ring inside white shapes\n"
                         "  Outer: ring outside white shapes\n"
                         "  Both:  centred on boundary",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Threshold", default_value=0.5,
                                 min_value=0.0, max_value=1.0, width=120,
                                 tag=self.thresh_id)
            dpg.add_slider_int(label="Thickness (px)", default_value=1,
                               min_value=1, max_value=30, width=120,
                               tag=self.thick_id)
            dpg.add_checkbox(label="Invert", default_value=False,
                             tag=self.invert_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Border Out")

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        thresh = float(dpg.get_value(self.thresh_id))
        thick  = int(dpg.get_value(self.thick_id))
        edge   = dpg.get_value(self.edge_id)
        invert = dpg.get_value(self.invert_id)

        # Flatten to grayscale and binarise
        if input_image.ndim == 3:
            gray = np.mean(input_image[:, :, :3], axis=2)
        else:
            gray = input_image.copy()

        binary = (gray > thresh).astype(np.uint8) * 255

        # Build a square kernel of the requested thickness
        k      = 2 * thick + 1
        kernel = np.ones((k, k), np.uint8)

        if edge == "Inner":
            # White pixels that touch black: white minus eroded-white
            eroded = cv2.erode(binary, kernel)
            result = cv2.subtract(binary, eroded)

        elif edge == "Outer":
            # Black pixels that touch white: dilated-white minus white
            dilated = cv2.dilate(binary, kernel)
            result  = cv2.subtract(dilated, binary)

        else:  # Both
            # Classic morphological gradient: dilate minus erode
            eroded  = cv2.erode(binary,  kernel)
            dilated = cv2.dilate(binary, kernel)
            result  = cv2.subtract(dilated, eroded)

        out = result.astype(np.float32) / 255.0
        if invert:
            out = 1.0 - out
        return np.dstack([out, out, out])


# --- TOOL 7: DISTANCE FIELD ---
class DistanceFieldNode(BaseNode):
    """
    Distance Field
    --------------
    Three modes:

    Edge Glow      — halo/glow around edges of a B&W mask (use after Canny).
    Interior Dome  — height gradient inside filled white shapes; great for
                     volumetric point clouds (interior rises like a hill).
    Color Distance — pick a target color; output = how far each pixel's color
                     is from that target.  0 (black) = exact match,
                     1 (white) = totally different.  Invert to get a bright
                     selection mask for the chosen color region.

    PARAMETERS (binary modes):
      Threshold     — binarize input at this level before the transform.
      Max Dist (px) — caps how far the glow/dome extends (0 = no cap).

    PARAMETERS (Color Distance mode):
      Target Color  — click the swatch to open the color picker.
      Color Space   — LAB is perceptually uniform (recommended); RGB is faster.
      Tolerance     — how quickly the mask falls off.  Low = tight selection
                      (only near-exact matches are white); High = loose.

    Shared:
      Normalize     — rescale output so the brightest pixel = 1.0.
      Invert        — flip the output (useful to turn a distance map into a
                      selection mask).
    """

    def build_ui(self):
        self.input_id        = dpg.generate_uuid()
        self.output_id       = dpg.generate_uuid()
        self.df_mode_id      = dpg.generate_uuid()
        # binary mode controls
        self.binary_grp_id   = dpg.generate_uuid()
        self.thresh_id       = dpg.generate_uuid()
        self.maxdist_id      = dpg.generate_uuid()
        # color distance controls
        self.color_grp_id    = dpg.generate_uuid()
        self.target_color_id = dpg.generate_uuid()
        self.color_space_id  = dpg.generate_uuid()
        self.tolerance_id    = dpg.generate_uuid()
        # shared
        self.norm_id         = dpg.generate_uuid()
        self.invert_id       = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image / Mask In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Distance Field")
            dpg.add_combo(["Edge Glow", "Interior Dome", "Color Distance"],
                          label="Mode", default_value="Edge Glow",
                          width=150, tag=self.df_mode_id)

            # Binary modes group (Edge Glow / Interior Dome)
            with dpg.group(tag=self.binary_grp_id, show=True):
                dpg.add_text("  Edge Glow: halo around edges\n"
                             "  Interior Dome: height inside shapes",
                             color=[120, 120, 120, 200])
                dpg.add_slider_float(label="Threshold", default_value=0.1,
                                     min_value=0.0, max_value=1.0,
                                     width=120, tag=self.thresh_id)
                dpg.add_slider_int(label="Max Distance (px)", default_value=30,
                                   min_value=0, max_value=300,
                                   width=120, tag=self.maxdist_id)
                dpg.add_text("  0 = no cap", color=[120, 120, 120, 200])

            # Color Distance group
            with dpg.group(tag=self.color_grp_id, show=False):
                dpg.add_text("  Target Color", color=[160, 160, 160, 200])
                dpg.add_color_edit(default_value=[255, 255, 255, 255],
                                   no_alpha=True, tag=self.target_color_id)
                dpg.add_combo(["LAB", "RGB"],
                              default_value="LAB", label="Color Space",
                              width=100, tag=self.color_space_id)
                dpg.add_slider_float(label="Tolerance", default_value=0.25,
                                     min_value=0.01, max_value=1.0,
                                     width=120, tag=self.tolerance_id)
                dpg.add_text("  Low = tight  /  High = loose",
                             color=[120, 120, 120, 200])

            dpg.add_separator()
            dpg.add_checkbox(label="Normalize", default_value=True,  tag=self.norm_id)
            dpg.add_checkbox(label="Invert",    default_value=False, tag=self.invert_id)

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Distance Field Out")

    def _on_mode_change(self, sender=None, app_data=None):
        is_color = (dpg.get_value(self.df_mode_id) == "Color Distance")
        dpg.configure_item(self.binary_grp_id, show=not is_color)
        dpg.configure_item(self.color_grp_id,  show=is_color)

    def process(self, input_image):
        import cv2
        if input_image is None:
            return None

        do_norm = dpg.get_value(self.norm_id)
        invert  = dpg.get_value(self.invert_id)
        df_mode = dpg.get_value(self.df_mode_id)

        # ---- Color Distance mode ----
        if df_mode == "Color Distance":
            rgba      = dpg.get_value(self.target_color_id)   # [r,g,b,a] 0-255
            cspace    = dpg.get_value(self.color_space_id)
            tolerance = float(dpg.get_value(self.tolerance_id))

            img = np.clip(input_image.astype(np.float32), 0.0, 1.0)
            if img.ndim == 2:
                img = np.dstack([img, img, img])
            elif img.shape[2] > 3:
                img = img[:, :, :3]

            tr, tg, tb = rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0

            if cspace == "LAB":
                img8   = (img * 255).astype(np.uint8)
                lab    = cv2.cvtColor(img8, cv2.COLOR_RGB2Lab).astype(np.float32)
                t8     = np.array([[[tr * 255, tg * 255, tb * 255]]], dtype=np.uint8)
                t_lab  = cv2.cvtColor(t8, cv2.COLOR_RGB2Lab).astype(np.float32)[0, 0]
                dL     = lab[:, :, 0] - t_lab[0]
                da     = lab[:, :, 1] - t_lab[1]
                db_    = lab[:, :, 2] - t_lab[2]
                dist   = np.sqrt(dL**2 + da**2 + db_**2)
                # LAB Euclidean max ≈ 200 (black→white across full gamut)
                dist   = dist / (200.0 * tolerance)
            else:  # RGB
                dr   = img[:, :, 0] - tr
                dg   = img[:, :, 1] - tg
                db_  = img[:, :, 2] - tb
                dist = np.sqrt(dr**2 + dg**2 + db_**2)
                # RGB Euclidean max = sqrt(3) ≈ 1.732
                dist = dist / (1.732 * tolerance)

            dist = np.clip(dist, 0.0, 1.0)

            if do_norm:
                mx = dist.max()
                if mx > 0:
                    dist = dist / mx

            if invert:
                dist = 1.0 - dist

            out = dist.astype(np.float32)
            return np.dstack([out, out, out])

        # ---- Binary distance transform modes ----
        thresh   = dpg.get_value(self.thresh_id)
        max_dist = int(dpg.get_value(self.maxdist_id))

        if len(input_image.shape) == 3:
            gray = np.mean(input_image[:, :, :3], axis=2)
        else:
            gray = input_image.copy()

        binary = (gray > thresh).astype(np.uint8) * 255

        if df_mode == "Edge Glow":
            binary = 255 - binary

        dist = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

        if max_dist > 0:
            dist = np.clip(dist, 0.0, float(max_dist))

        if do_norm:
            max_val = dist.max()
            if max_val > 0:
                dist = dist / max_val
        else:
            dist = np.clip(dist, 0, 1)

        if invert:
            dist = 1.0 - dist

        out = dist.astype(np.float32)
        if out.ndim == 2:
            out = np.dstack((out, out, out))
        return out


# --- TOOL: FOG REVEAL ---
class FogRevealNode(BaseNode):
    """
    Fog Reveal
    ----------
    Recovers scene detail hidden behind fog, haze, or translucent overlays.
    Based on the observation that fog adds a uniform veil (the "airlight") and
    attenuates the scene by a transmission factor T:

        captured = scene × T + airlight × (1 - T)
        →  scene = (captured - airlight) / T + airlight

    TWO MODES:

    Dark Channel Prior (automatic)
        Estimates the fog layer without any colour picking.
        Works by finding the minimum colour channel value in local patches —
        in real scenes this "dark channel" is nearly black; fog raises it.
        The patch size controls how locally the fog is estimated (larger =
        smoother, smaller = more detailed but noisier).

    Fog Colour Subtract (manual)
        You pick the fog/haze colour (the pale tint of the fog itself —
        often near-white, cool grey, or slightly warm).  The node estimates
        the transmission from how much that colour has bled into the image,
        then inverts it.  Good for artistic control and known fog colours.

    OUTPUTS:
        Revealed Image  — the recovered scene.
        Fog Density Map — grayscale map: bright = thick fog / strong veil.
                          Feed this to RegionApply or DistanceField to apply
                          other effects only where fog is present.

    PARAMETERS (shared):
        Strength        — how aggressively to remove the fog (0 = off, 1 = full).
        Trans. Floor    — minimum transmission allowed.  Raise if the result
                          is noisy or over-brightened in dense fog areas.
        Boost           — extra contrast stretch applied after removal.
                          Pulls back detail that was compressed by the fog.

    PARAMETERS (Dark Channel mode):
        Patch Size      — local neighbourhood for dark channel estimation.
                          Larger = smoother transition, smaller = finer detail.

    PARAMETERS (Fog Colour mode):
        Fog Colour      — click the swatch and pick the colour of the fog.
    """

    def build_ui(self):
        self.input_id       = dpg.generate_uuid()
        self.output_id      = dpg.generate_uuid()
        self.trans_out_id   = dpg.generate_uuid()

        self.mode_id        = dpg.generate_uuid()
        self.strength_id    = dpg.generate_uuid()
        self.trans_floor_id = dpg.generate_uuid()
        self.boost_id       = dpg.generate_uuid()
        self.iters_id       = dpg.generate_uuid()

        # Dark Channel controls
        self.dc_grp_id      = dpg.generate_uuid()
        self.patch_id       = dpg.generate_uuid()

        # Fog Colour controls
        self.fc_grp_id      = dpg.generate_uuid()
        self.fog_color_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Fog Reveal")
            dpg.add_combo(["Dark Channel Prior", "Fog Colour Subtract"],
                          default_value="Dark Channel Prior",
                          label="Mode", width=170, tag=self.mode_id)

            # Dark Channel group
            with dpg.group(tag=self.dc_grp_id, show=True):
                dpg.add_slider_int(label="Patch Size", default_value=15,
                                   min_value=3, max_value=61,
                                   width=140, tag=self.patch_id)
                dpg.add_text("  Larger = smoother fog estimate",
                             color=[120, 120, 120, 200])

            # Fog Colour group
            with dpg.group(tag=self.fc_grp_id, show=False):
                dpg.add_text("  Fog / Haze Colour", color=[160, 160, 160, 200])
                dpg.add_color_edit(default_value=[220, 220, 220, 255],
                                   no_alpha=True, tag=self.fog_color_id)
                dpg.add_text("  Pick the pale tint of the fog itself",
                             color=[120, 120, 120, 200])

            dpg.add_separator()
            dpg.add_slider_float(label="Strength", default_value=0.9,
                                 min_value=0.0, max_value=1.0,
                                 width=140, tag=self.strength_id)
            dpg.add_slider_float(label="Trans. Floor", default_value=0.1,
                                 min_value=0.01, max_value=0.9,
                                 width=140, tag=self.trans_floor_id)
            dpg.add_text("  Raise if result is noisy in dense fog",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Boost", default_value=1.0,
                                 min_value=1.0, max_value=4.0,
                                 width=140, tag=self.boost_id)
            dpg.add_text("  Contrast stretch after fog removal",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_slider_int(label="Iterations", default_value=1,
                               min_value=1, max_value=8,
                               width=140, tag=self.iters_id)
            dpg.add_text("  Each pass feeds result back as input",
                         color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Revealed Image")

        with dpg.node_attribute(tag=self.trans_out_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Fog Density Map")

    def _on_mode_change(self, sender=None, app_data=None):
        is_dc = (dpg.get_value(self.mode_id) == "Dark Channel Prior")
        dpg.configure_item(self.dc_grp_id, show=is_dc)
        dpg.configure_item(self.fc_grp_id, show=not is_dc)

    def _dark_channel(self, img, patch):
        """Minimum channel value in a local patch — the fog indicator."""
        import cv2
        min_ch = np.min(img, axis=2)                         # per-pixel min channel
        kernel = np.ones((patch, patch), np.uint8)
        return cv2.erode(min_ch, kernel)                     # local minimum (erosion)

    def _estimate_airlight(self, img, dark):
        """Pick airlight from the top 0.1% brightest dark-channel pixels."""
        n_pixels = dark.size
        n_top    = max(1, int(n_pixels * 0.001))
        flat_idx = np.argsort(dark.ravel())[-n_top:]         # indices of brightest
        h, w     = img.shape[:2]
        rows     = flat_idx // w
        cols     = flat_idx %  w
        return img[rows, cols, :].max(axis=0)                # brightest RGB among them

    def process(self, img):
        import cv2
        if img is None:
            return None, None

        if self.is_bypassed():
            flat = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.float32)
            return img, flat

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        if src.ndim == 2:
            src = np.dstack([src, src, src])
        elif src.shape[2] > 3:
            src = src[:, :, :3]

        strength    = float(dpg.get_value(self.strength_id))
        trans_floor = float(dpg.get_value(self.trans_floor_id))
        boost       = float(dpg.get_value(self.boost_id))
        mode        = dpg.get_value(self.mode_id)
        iterations  = max(1, int(dpg.get_value(self.iters_id)))

        if mode == "Dark Channel Prior":
            patch = int(dpg.get_value(self.patch_id))
            if patch % 2 == 0:
                patch += 1
            rgba = None
        else:
            rgba = dpg.get_value(self.fog_color_id)
            patch = None

        current     = src.copy()
        t_smooth    = None

        for _ in range(iterations):
            if mode == "Dark Channel Prior":
                dark   = self._dark_channel(current, patch)
                A      = self._estimate_airlight(current, dark)
                A_safe = np.maximum(A, 0.001)
                dc_norm = np.min(current / A_safe[np.newaxis, np.newaxis, :], axis=2)
                t_raw   = 1.0 - strength * dc_norm
            else:
                A      = np.array([rgba[0], rgba[1], rgba[2]], dtype=np.float32) / 255.0
                A_safe = np.maximum(A, 0.001)
                dc_norm = np.min(current / A_safe[np.newaxis, np.newaxis, :], axis=2)
                t_raw   = 1.0 - strength * np.clip(dc_norm, 0.0, 1.0)

            # Smooth transmission to reduce halo at hard edges
            t_map    = np.clip(t_raw, trans_floor, 1.0).astype(np.float32)
            t8       = (t_map * 255).astype(np.uint8)
            t_smooth = cv2.bilateralFilter(t8, d=15, sigmaColor=75, sigmaSpace=75)
            t_smooth = np.clip(t_smooth.astype(np.float32) / 255.0, trans_floor, 1.0)

            # Scene recovery: J = (I - A) / t + A
            t3      = t_smooth[:, :, np.newaxis]
            current = (current - A[np.newaxis, np.newaxis, :]) / t3 + A[np.newaxis, np.newaxis, :]
            current = np.clip(current, 0.0, 1.0)

        # Optional boost applied once after all iterations
        if boost > 1.0:
            current = np.clip(current * boost, 0.0, 1.0)

        # Fog density map from the final transmission pass
        fog_density = 1.0 - t_smooth
        fog_density = np.dstack([fog_density, fog_density, fog_density])

        return current.astype(np.float32), fog_density.astype(np.float32)


# --- TOOL: MULTI-SCALE RETINEX ---
class MultiScaleRetinexNode(BaseNode):
    """
    Multi-Scale Retinex
    -------------------
    Separates an image into two layers:

    Reflectance  — the "true" surface colour and texture, with fog, glare,
                   shadows, and uneven lighting removed.  Excellent pre-edge
                   input: structures that were hidden in the haze appear clearly.
    Illumination — the low-frequency lighting pattern that was subtracted
                   out.  Use as a mask to see WHERE the fog or glare was
                   strongest.

    Internally, MSR computes a weighted average of log-differences between
    the image and Gaussian-blurred versions at three different scales:
      Fine   ≈ local micro-contrast
      Mid    ≈ regional shading
      Coarse ≈ global fog / atmospheric haze

    PARAMETERS:
      Fine / Mid / Coarse — Gaussian sigma for each scale.
      Gain / Offset       — scale and shift the reflectance output.
      Normalize           — stretch reflectance to fill 0–1.
    """

    def build_ui(self):
        self.input_id        = dpg.generate_uuid()
        self.output_id       = dpg.generate_uuid()   # reflectance
        self.illum_out_id    = dpg.generate_uuid()   # illumination

        self.sigma_fine_id   = dpg.generate_uuid()
        self.sigma_mid_id    = dpg.generate_uuid()
        self.sigma_coarse_id = dpg.generate_uuid()
        self.gain_id         = dpg.generate_uuid()
        self.offset_id       = dpg.generate_uuid()
        self.norm_id         = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Multi-Scale Retinex")
            dpg.add_text("— Scales —", color=[160, 160, 160, 200])
            dpg.add_slider_int(label="Fine",   tag=self.sigma_fine_id,
                               default_value=15,  min_value=2,   max_value=100, width=130)
            dpg.add_slider_int(label="Mid",    tag=self.sigma_mid_id,
                               default_value=50,  min_value=10,  max_value=300, width=130)
            dpg.add_slider_int(label="Coarse", tag=self.sigma_coarse_id,
                               default_value=100, min_value=50,  max_value=500, width=130)
            dpg.add_separator()
            dpg.add_slider_float(label="Gain",   tag=self.gain_id,
                                 default_value=1.0, min_value=0.1, max_value=5.0, width=130)
            dpg.add_slider_float(label="Offset", tag=self.offset_id,
                                 default_value=0.5, min_value=0.0, max_value=1.0, width=130)
            dpg.add_checkbox(label="Normalize", tag=self.norm_id, default_value=True)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Reflectance")

        with dpg.node_attribute(tag=self.illum_out_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Illumination Map")

    def process(self, img):
        import cv2
        if img is None:
            return None, None
        if self.is_bypassed():
            return img, np.zeros(img.shape[:2] + (3,), dtype=np.float32)

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        if src.ndim == 2:
            src = np.dstack([src, src, src])
        elif src.shape[2] > 3:
            src = src[:, :, :3]

        sigmas = [
            max(2, int(dpg.get_value(self.sigma_fine_id))),
            max(2, int(dpg.get_value(self.sigma_mid_id))),
            max(2, int(dpg.get_value(self.sigma_coarse_id))),
        ]
        gain    = float(dpg.get_value(self.gain_id))
        offset  = float(dpg.get_value(self.offset_id))
        do_norm = dpg.get_value(self.norm_id)

        log_src = np.log1p(src * 255.0)
        msr_acc = np.zeros_like(log_src)

        for sigma in sigmas:
            blurred  = cv2.GaussianBlur(src, (0, 0), float(sigma))
            msr_acc += log_src - np.log1p(blurred * 255.0)

        msr_acc /= len(sigmas)

        reflectance = msr_acc * gain + offset
        if do_norm:
            mn, mx = reflectance.min(), reflectance.max()
            if mx > mn:
                reflectance = (reflectance - mn) / (mx - mn)

        reflectance  = np.clip(reflectance, 0.0, 1.0).astype(np.float32)

        # Illumination: the coarse-scale blur approximates the lighting layer
        illumination = cv2.GaussianBlur(src, (0, 0), float(sigmas[2]))
        illumination = np.clip(illumination, 0.0, 1.0).astype(np.float32)

        return reflectance, illumination


# --- TOOL: DETAIL SEPARATION ---
class DetailSeparationNode(BaseNode):
    """
    Detail Separation
    -----------------
    Splits an image into two layers via bilateral filtering:

    Detail  — fine texture, micro-edges, subtle structure.  Everything that
              varies at a small scale.  The large shapes and lighting are
              subtracted out, leaving only structural information — great
              input for edge detection or the point cloud.
    Base    — large-scale shapes, tones, and colour.  The low-frequency
              skeleton of the image, without fine texture.

    Detail is centred at 0.5: values above 0.5 are brighter than the base
    layer at that spot; values below 0.5 are darker.

    PARAMETERS:
      Base Radius   — bilateral filter neighbourhood size.  Larger = more
                      texture ends up in the detail layer.
      Colour σ      — how different in colour pixels can be and still be
                      blended in the base.  Low = hard colour stops in base.
      Detail Boost  — amplify the detail layer so subtle texture is visible.
    """

    def build_ui(self):
        self.input_id     = dpg.generate_uuid()
        self.detail_id    = dpg.generate_uuid()
        self.base_id      = dpg.generate_uuid()
        self.output_id    = self.detail_id   # alias for generic pipeline guard

        self.radius_id    = dpg.generate_uuid()
        self.color_sig_id = dpg.generate_uuid()
        self.boost_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Detail Separation")
            dpg.add_slider_int(label="Base Radius", tag=self.radius_id,
                               default_value=15, min_value=3, max_value=60, width=140)
            dpg.add_slider_float(label="Colour σ", tag=self.color_sig_id,
                                 default_value=75.0, min_value=5.0, max_value=200.0, width=140)
            dpg.add_text("  Low = hard colour boundaries in base",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Detail Boost", tag=self.boost_id,
                                 default_value=2.0, min_value=1.0, max_value=8.0, width=140)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.detail_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Detail Layer")

        with dpg.node_attribute(tag=self.base_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Base Layer")

    def process(self, img):
        import cv2
        if img is None:
            return None, None
        if self.is_bypassed():
            return img, img

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        if src.ndim == 2:
            src = np.dstack([src, src, src])
        elif src.shape[2] > 3:
            src = src[:, :, :3]

        radius    = max(1, int(dpg.get_value(self.radius_id)))
        color_sig = float(dpg.get_value(self.color_sig_id))
        boost     = float(dpg.get_value(self.boost_id))

        src8  = (src * 255).astype(np.uint8)
        base8 = cv2.bilateralFilter(src8, d=radius,
                                    sigmaColor=color_sig, sigmaSpace=float(radius))
        base   = base8.astype(np.float32) / 255.0
        # Detail centred at 0.5 so both bright and dark residuals are visible
        detail = np.clip((src - base) * boost + 0.5, 0.0, 1.0).astype(np.float32)
        base   = np.clip(base, 0.0, 1.0).astype(np.float32)

        return detail, base


# --- TOOL: DIFFERENCE OF GAUSSIANS ---
class DifferenceOfGaussiansNode(BaseNode):
    """
    Difference of Gaussians (DoG)
    -----------------------------
    A bandpass filter that isolates features within a specific SIZE range.
    Subtracts two differently-blurred versions of the image:

        DoG = Blur(inner σ) − Blur(outer σ)

    Highlights structures LARGER than the inner blur but SMALLER than the
    outer blur.  Use it to isolate "things of this scale" — ripples, a
    particular texture, fog wisps, or objects of a known size — while
    ignoring both smaller noise and larger shapes.

    MODES:
      Abs (both sides)    — |DoG|, shows both bright and dark features.
      Raw (centred 0.5)   — signed result, dark side visible as shadow.
      Zero-Cross (edges)  — only pixels at sign-change boundaries (LoG edges).
                            Very clean, scale-specific edge map.

    PARAMETERS:
      Inner σ / Outer σ   — size range to isolate.  Outer must be larger.
      Boost               — amplify the output.
      Normalize           — stretch to fill 0–1.
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()

        self.inner_id  = dpg.generate_uuid()
        self.outer_id  = dpg.generate_uuid()
        self.boost_id  = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()
        self.norm_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Difference of Gaussians")
            dpg.add_slider_float(label="Inner σ", tag=self.inner_id,
                                 default_value=1.0, min_value=0.5, max_value=50.0, width=130)
            dpg.add_slider_float(label="Outer σ", tag=self.outer_id,
                                 default_value=4.0, min_value=1.0, max_value=100.0, width=130)
            dpg.add_text("  Outer must be larger than Inner",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Boost", tag=self.boost_id,
                                 default_value=3.0, min_value=1.0, max_value=20.0, width=130)
            dpg.add_combo(["Abs (both sides)", "Raw (centred 0.5)", "Zero-Cross (edges)"],
                          default_value="Abs (both sides)", label="Mode",
                          width=160, tag=self.mode_id)
            dpg.add_checkbox(label="Normalize", tag=self.norm_id, default_value=True)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("DoG Out")

    def process(self, img):
        import cv2
        if img is None:
            return None
        if self.is_bypassed():
            return img

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        gray = np.mean(src[:, :, :3], axis=2) if src.ndim == 3 else src.copy()

        inner   = float(dpg.get_value(self.inner_id))
        outer   = max(inner + 0.5, float(dpg.get_value(self.outer_id)))
        boost   = float(dpg.get_value(self.boost_id))
        mode    = dpg.get_value(self.mode_id)
        do_norm = dpg.get_value(self.norm_id)

        g1  = cv2.GaussianBlur(gray, (0, 0), inner)
        g2  = cv2.GaussianBlur(gray, (0, 0), outer)
        dog = g1 - g2

        if mode == "Zero-Cross (edges)":
            pos        = (dog > 0).astype(np.float32)
            neighbor   = cv2.filter2D(pos, -1, np.ones((3, 3), np.float32))
            zero_cross = ((pos > 0) & (neighbor < 9)) | ((pos == 0) & (neighbor > 0) & (neighbor < 9))
            result     = zero_cross.astype(np.float32)
        elif mode == "Abs (both sides)":
            result = np.abs(dog) * boost
        else:  # Raw
            result = dog * boost + 0.5

        if do_norm and mode != "Zero-Cross (edges)":
            mn, mx = result.min(), result.max()
            if mx > mn:
                result = (result - mn) / (mx - mn)

        result = np.clip(result, 0.0, 1.0).astype(np.float32)
        return np.dstack([result, result, result])


# --- TOOL: ANISOTROPIC DIFFUSION ---
class AnisotropicDiffusionNode(BaseNode):
    """
    Anisotropic Diffusion (Perona-Malik)
    ------------------------------------
    An iterative filter that smooths WITHIN image regions while sharpening
    ACROSS edges.  Unlike Gaussian blur (which softens everything equally),
    this one "knows" where edges are and refuses to blur across them — so
    real boundaries emerge crisper while flat areas get cleaner.

    Very useful before edge detection: it removes noise and fine texture
    below the Kappa threshold, leaving only the structure you actually want
    to trace.  Also good for cleaning up fog-reveal output before thresholding.

    PARAMETERS:
      Iterations  — how many diffusion steps.  More = stronger smoothing.
                    Start low (5–15) and increase until noise clears.
      Kappa       — edge sensitivity (0–1).
                    Low = only preserve very sharp transitions.
                    High = preserve even gentle gradients.
      Gamma       — step size per iteration (max 0.25 for stability).
      Mode        — PM1 (exp decay, stronger edge lock) or
                    PM2 (rational, wider preservation zone around edges).
    """

    def build_ui(self):
        self.input_id  = dpg.generate_uuid()
        self.output_id = dpg.generate_uuid()

        self.iters_id  = dpg.generate_uuid()
        self.kappa_id  = dpg.generate_uuid()
        self.gamma_id  = dpg.generate_uuid()
        self.mode_id   = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Anisotropic Diffusion")
            dpg.add_slider_int(label="Iterations", tag=self.iters_id,
                               default_value=10, min_value=1, max_value=50, width=130)
            dpg.add_slider_float(label="Kappa", tag=self.kappa_id,
                                 default_value=0.15, min_value=0.01, max_value=1.0, width=130)
            dpg.add_text("  Low = only hard edges preserved\n"
                         "  High = gentle gradients preserved",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Gamma", tag=self.gamma_id,
                                 default_value=0.2, min_value=0.05, max_value=0.25, width=130)
            dpg.add_combo(["PM1 (exp)", "PM2 (rational)"],
                          default_value="PM2 (rational)", label="Mode",
                          width=120, tag=self.mode_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Diffused Out")

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        src = np.clip(img.astype(np.float32), 0.0, 1.0)
        if src.ndim == 2:
            src = np.dstack([src, src, src])
        elif src.shape[2] > 3:
            src = src[:, :, :3]

        iters = int(dpg.get_value(self.iters_id))
        kappa = float(dpg.get_value(self.kappa_id))
        gamma = float(dpg.get_value(self.gamma_id))
        mode  = dpg.get_value(self.mode_id)

        u = src.copy()
        for _ in range(iters):
            n = np.roll(u, -1, axis=0) - u
            s = np.roll(u,  1, axis=0) - u
            e = np.roll(u, -1, axis=1) - u
            w = np.roll(u,  1, axis=1) - u
            if mode == "PM1 (exp)":
                cn = np.exp(-(n / kappa) ** 2)
                cs = np.exp(-(s / kappa) ** 2)
                ce = np.exp(-(e / kappa) ** 2)
                cw = np.exp(-(w / kappa) ** 2)
            else:
                cn = 1.0 / (1.0 + (n / kappa) ** 2)
                cs = 1.0 / (1.0 + (s / kappa) ** 2)
                ce = 1.0 / (1.0 + (e / kappa) ** 2)
                cw = 1.0 / (1.0 + (w / kappa) ** 2)
            u = u + gamma * (cn*n + cs*s + ce*e + cw*w)

        return np.clip(u, 0.0, 1.0).astype(np.float32)


# --- TOOL: SOFTEN & DITHER ---
class SoftenArtifactsNode(BaseNode):
    """
    Soften & Dither
    ---------------
    Reduces the "blocky voxel" and harsh-step artifacts that appear when
    aggressive processing creates hard binary transitions — especially visible
    in point clouds where pixel brightness drives height.

    TWO TOOLS IN ONE:

    Feather Hard Edges
        Detects abrupt transitions (where pixels jump sharply) and applies
        a smooth gradient across them.  Flat regions stay untouched.
        A light Feather Radius (2–4) is usually enough to round off harsh
        corners without losing real structure.

    Dither (break up banding)
        Adds a controlled pattern of noise to break up the stepped gradients
        that cause cliff-edges in point clouds.  Two types:
          Ordered (Bayer) — a precise regular pattern, nearly invisible at
                            normal viewing distance, very accurate.
          Random (Film)   — organic, irregular, looks like film grain.

    PARAMETERS:
      Feather Radius    — pixels to smooth across a hard step.  0 = off.
      Edge Threshold    — only feather transitions sharper than this value.
      Dither Amount     — strength of the noise pattern.  0 = off.
      Dither Type       — Ordered Bayer / Random Film Grain.
    """

    def build_ui(self):
        self.input_id       = dpg.generate_uuid()
        self.output_id      = dpg.generate_uuid()

        self.feather_id     = dpg.generate_uuid()
        self.thresh_id      = dpg.generate_uuid()
        self.dither_id      = dpg.generate_uuid()
        self.dither_type_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image / Mask In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Soften & Dither")
            dpg.add_separator()
            dpg.add_text("— Feather Hard Edges —", color=[160, 160, 160, 200])
            dpg.add_slider_int(label="Feather Radius", tag=self.feather_id,
                               default_value=0, min_value=0, max_value=20, width=140)
            dpg.add_slider_float(label="Edge Threshold", tag=self.thresh_id,
                                 default_value=0.1, min_value=0.0, max_value=1.0, width=140)
            dpg.add_text("  Only feather steps sharper than this",
                         color=[120, 120, 120, 200])
            dpg.add_separator()
            dpg.add_text("— Dither (break up banding) —", color=[160, 160, 160, 200])
            dpg.add_slider_float(label="Dither Amount", tag=self.dither_id,
                                 default_value=0.0, min_value=0.0, max_value=0.5, width=140)
            dpg.add_combo(["Ordered (Bayer)", "Random (Film Grain)"],
                          default_value="Ordered (Bayer)", label="Dither Type",
                          width=150, tag=self.dither_type_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Softened Out")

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

        feather     = int(dpg.get_value(self.feather_id))
        thresh      = float(dpg.get_value(self.thresh_id))
        dither_amt  = float(dpg.get_value(self.dither_id))
        dither_type = dpg.get_value(self.dither_type_id)

        result = src.copy()

        if feather > 0:
            gray = np.mean(src[:, :, :3], axis=2)
            gx   = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy   = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(gx**2 + gy**2)
            edge_mask = (grad > thresh).astype(np.uint8)
            k = feather * 2 + 1
            edge_dilated = cv2.dilate(edge_mask, np.ones((k, k), np.uint8)).astype(np.float32)
            blurred = cv2.GaussianBlur(result, (k, k), feather / 2.0)
            m3      = edge_dilated[:, :, np.newaxis]
            result  = result * (1.0 - m3) + blurred * m3

        if dither_amt > 0:
            h, w = result.shape[:2]
            if dither_type == "Ordered (Bayer)":
                bayer = np.array([
                    [ 0, 32,  8, 40,  2, 34, 10, 42],
                    [48, 16, 56, 24, 50, 18, 58, 26],
                    [12, 44,  4, 36, 14, 46,  6, 38],
                    [60, 28, 52, 20, 62, 30, 54, 22],
                    [ 3, 35, 11, 43,  1, 33,  9, 41],
                    [51, 19, 59, 27, 49, 17, 57, 25],
                    [15, 47,  7, 39, 13, 45,  5, 37],
                    [63, 31, 55, 23, 61, 29, 53, 21],
                ], dtype=np.float32) / 64.0 - 0.5
                reps_y  = h // 8 + 1
                reps_x  = w // 8 + 1
                pattern = np.tile(bayer, (reps_y, reps_x))[:h, :w]
                noise   = pattern[:, :, np.newaxis] * dither_amt
            else:
                noise = (np.random.random((h, w, 1)) - 0.5) * dither_amt
            result = np.clip(result + noise, 0.0, 1.0)

        return result.astype(np.float32)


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


class EdgeGravityNode(BaseNode):
    """
    Edge Gravity — Watercolor Wash
    -------------------------------
    Warps the image so that content flows toward the boundaries defined by an
    edge mask. Simulates the watercolor pigment-accumulation effect where paint
    migrates from the interior of a wash toward the drying edges.

    THREE INPUTS:
      Image      — the colour content to warp (e.g. your source photo)
      Edge Mask  — thin boundary lines: WHAT the pixels flow toward.
                   Feed from an Edge Finder or Mask Border node.
      Draw Zone  — filled solid region: WHERE the pull is allowed.
                   Feed from a Threshold / Color Mask node.
                   Outside this zone the image passes through untouched.
                   Leave unconnected to let the effect apply everywhere.

    PARAMETERS:
      Draw Strength — pixels of displacement at maximum pull.
                      Low (2–5): subtle darkening. High (20–40): strong bloom.
      Magnetism     — how deep into the interior the pull reaches.
                      Low (5–15): tight crisp edge band.
                      High (60–150): broad wash from far inside.
      Edge Thresh   — brightness cutoff for the Edge Mask input.
      Iterations    — repeat the warp N times for more intense build-up.

    WORKFLOW:
      Threshold Node  → Draw Zone  (filled mask = allowed area)
      Mask Border Node → Edge Mask (boundary lines = attractor)
      Image Loader    → Image      (colour content to flow)
      → Viewer / accumulator / further processing
    """

    def build_ui(self):
        self.img_id       = dpg.generate_uuid()
        self.edge_id      = dpg.generate_uuid()
        self.zone_id      = dpg.generate_uuid()
        self.output_id    = dpg.generate_uuid()
        self.strength_id  = dpg.generate_uuid()
        self.magnet_id    = dpg.generate_uuid()
        self.thresh_id    = dpg.generate_uuid()
        self.iters_id     = dpg.generate_uuid()
        self.deepen_id    = dpg.generate_uuid()
        self.fade_id      = dpg.generate_uuid()
        self.ramp_mode_id = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.img_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image")

        with dpg.node_attribute(tag=self.edge_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Edge Mask  (boundary attractor)")

        with dpg.node_attribute(tag=self.zone_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Draw Zone  (filled mask, optional)")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Edge Gravity")
            dpg.add_slider_float(label="Draw Strength", default_value=8.0,
                                 min_value=0.0, max_value=50.0, width=140, tag=self.strength_id)
            dpg.add_slider_float(label="Magnetism",     default_value=30.0,
                                 min_value=1.0, max_value=200.0, width=140, tag=self.magnet_id)
            dpg.add_slider_float(label="Edge Thresh",   default_value=0.1,
                                 min_value=0.01, max_value=0.9, width=140, tag=self.thresh_id)
            dpg.add_slider_int(  label="Iterations",    default_value=1,
                                 min_value=1, max_value=6, width=140, tag=self.iters_id)
            dpg.add_separator()
            dpg.add_text("— Color Effect —", color=[160, 160, 160, 200])
            dpg.add_combo(["Watercolor Ramp", "Uniform Boost"],
                          default_value="Watercolor Ramp", label="Mode",
                          width=140, tag=self.ramp_mode_id)
            dpg.add_text("  Ramp: edge=dark+saturated, centre=washed\n"
                         "  Uniform: flat boost across whole zone",
                         color=[120, 120, 120, 200])
            dpg.add_slider_float(label="Edge Deepen",   default_value=0.0,
                                 min_value=0.0, max_value=1.0, width=140, tag=self.deepen_id)
            dpg.add_slider_float(label="Center Fade",   default_value=0.0,
                                 min_value=0.0, max_value=1.0, width=140, tag=self.fade_id)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Warped Out")

    # ------------------------------------------------------------------
    def process(self, img_in, edge_in, zone_in=None):
        if img_in is None:
            return None

        img = np.clip(img_in.astype(np.float32), 0.0, 1.0)
        if img.ndim == 2:
            img = np.dstack([img, img, img])
        elif img.ndim != 3:
            return None
        if img.shape[2] > 3:
            img = img[:, :, :3]

        # Edge mask — the attractor boundary
        if edge_in is not None:
            edge = edge_in.astype(np.float32)
            if edge.ndim == 3:
                edge = np.max(edge, axis=2)
        else:
            R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
            edge = 0.299*R + 0.587*G + 0.114*B

        _s = dpg.get_value(self.strength_id)
        if _s is None:
            return input_image
        strength = float(_s)
        magnet   = max(float(dpg.get_value(self.magnet_id) or 30.0), 1.0)
        thresh   = float(dpg.get_value(self.thresh_id)   or 0.1)
        iters    = int(dpg.get_value(self.iters_id)      or 1)

        if strength < 0.01:
            return img.astype(np.float32)

        # Distance field from edge mask
        binary_edges  = (edge > thresh).astype(np.uint8)
        interior_mask = ((1 - binary_edges) * 255).astype(np.uint8)
        dist          = cv2.distanceTransform(interior_mask, cv2.DIST_L2, 5)

        # Gradient points AWAY from nearest edge; sampling in that direction
        # at edge positions pulls interior colour toward the boundary.
        dy_grad, dx_grad = np.gradient(dist)
        grad_mag = np.sqrt(dx_grad**2 + dy_grad**2) + 1e-6
        dx_unit  = (dx_grad / grad_mag).astype(np.float32)
        dy_unit  = (dy_grad / grad_mag).astype(np.float32)

        pull   = (strength * np.exp(-dist / magnet)).astype(np.float32)
        disp_x = pull * dx_unit
        disp_y = pull * dy_unit

        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = np.clip(xx + disp_x, 0.0, w - 1.0)
        map_y = np.clip(yy + disp_y, 0.0, h - 1.0)

        current = img.copy()
        for _ in range(iters):
            current = cv2.remap(current, map_x, map_y,
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Color effect — darken at edges and/or wash out the centre.
        deepen    = float(dpg.get_value(self.deepen_id)   or 0.0)
        fade      = float(dpg.get_value(self.fade_id)     or 0.0)
        ramp_mode = dpg.get_value(self.ramp_mode_id) or "Watercolor Ramp"

        if deepen > 0.0 or fade > 0.0:
            # edge_prox: 1 at boundary, 0 deep inside (same decay as the warp)
            edge_prox = np.exp(-dist / magnet).astype(np.float32)

            if ramp_mode == "Watercolor Ramp":
                ep3 = edge_prox[:, :, np.newaxis]
                cp3 = (1.0 - edge_prox)[:, :, np.newaxis]
                if deepen > 0.0:
                    # Darken right at the edge — pigment concentration
                    current = current * np.clip(1.0 - ep3 * deepen, 0.0, 1.0)
                if fade > 0.0:
                    # Push centre toward white — diluted wash in the middle
                    current = current + cp3 * fade * (1.0 - current)
            else:  # Uniform Boost
                # Apply both values flat across the whole zone — no gradient
                if deepen > 0.0:
                    current = current * np.clip(1.0 - deepen, 0.0, 1.0)
                if fade > 0.0:
                    current = current + fade * (1.0 - current)

            current = np.clip(current, 0.0, 1.0)

        # Draw Zone — gate where the effect is applied.
        # Outside the zone the original image passes through unchanged.
        if zone_in is not None:
            zone = zone_in.astype(np.float32)
            if zone.ndim == 3:
                zone = np.max(zone, axis=2)
            if zone.shape != (h, w):
                zone = cv2.resize(zone, (w, h), interpolation=cv2.INTER_LINEAR)
            zone3   = np.dstack([zone, zone, zone])
            current = img * (1.0 - zone3) + current * zone3

        return np.clip(current, 0.0, 1.0).astype(np.float32)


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


class FrameRampNode(BaseNode):
    """
    Frame Ramp
    ----------
    Linearly interpolates one image adjustment from a Start value to an End
    value across a range of frames.  Perfect for sunrise / sunset shoots where
    you need gamma or brightness to drift slowly over hundreds of frames.

    HOW IT WORKS:
      Set Start Frame and End Frame to the frame numbers where you want the
      effect to begin and finish.  Before Start Frame the value stays at
      Start Value; after End Frame it stays at End Value.

    ADJUSTMENTS:
      Gamma   — power curve (>1 darkens, <1 lightens mid-tones).
                Use to compensate for rising/falling exposure.
      Exposure — multiply (>1 brighter, <1 darker). Like the exposure
                dial on a camera.
      Brightness — add a flat offset (positive = lighter, negative = darker).
      Contrast  — stretches values away from 0.5.  >1 = more contrast,
                <1 = washed out.  1.0 = no change.
      Saturation — multiplies colour vividness in HSV space.
                0 = greyscale, 1 = unchanged, >1 = oversaturated.

    READING THE DISPLAY:
      The "Frame N  val=X.XX" label shows the exact value being applied on
      the current frame — handy to confirm the ramp is working.

    TIPS:
      - Chain multiple Frame Ramp nodes for independent gamma + saturation ramps.
      - The Bypass checkbox passes the image through untouched.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.sf_id      = dpg.generate_uuid()
        self.ef_id      = dpg.generate_uuid()
        self.sv_id      = dpg.generate_uuid()
        self.ev_id      = dpg.generate_uuid()
        self.info_id    = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Frame Ramp")
            dpg.add_separator()
            dpg.add_combo(
                ["Gamma", "Exposure", "Brightness", "Contrast", "Saturation"],
                default_value="Gamma", width=140, tag=self.mode_id,
                label="Adjustment"
            )
            dpg.add_separator()
            dpg.add_input_int(label="Start Frame", default_value=0,   width=100, tag=self.sf_id)
            dpg.add_input_int(label="End Frame",   default_value=300, width=100, tag=self.ef_id)
            dpg.add_separator()
            dpg.add_drag_float(label="Start Value", default_value=1.0,
                               speed=0.005, width=100, tag=self.sv_id)
            dpg.add_drag_float(label="End Value",   default_value=0.5,
                               speed=0.005, width=100, tag=self.ev_id)
            dpg.add_separator()
            dpg.add_text("Frame —  val=—", tag=self.info_id, color=[180, 220, 180, 255])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Adjusted Out")

    def _interp(self):
        sf = int(dpg.get_value(self.sf_id))
        ef = int(dpg.get_value(self.ef_id))
        sv = float(dpg.get_value(self.sv_id))
        ev = float(dpg.get_value(self.ev_id))
        f  = BaseNode._current_frame
        if ef <= sf:
            t = 1.0
        else:
            t = max(0.0, min(1.0, (f - sf) / (ef - sf)))
        return sv + t * (ev - sv), f

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        val, frame = self._interp()
        mode = dpg.get_value(self.mode_id)

        try:
            dpg.set_value(self.info_id, f"Frame {frame}  val={val:.3f}")
        except Exception:
            pass

        img = np.clip(img, 0.0, 1.0).astype(np.float32)

        if mode == "Gamma":
            val = max(val, 0.01)
            return np.clip(np.power(img, val), 0, 1)

        elif mode == "Exposure":
            return np.clip(img * val, 0, 1)

        elif mode == "Brightness":
            return np.clip(img + val, 0, 1)

        elif mode == "Contrast":
            # Scale around 0.5
            return np.clip((img - 0.5) * val + 0.5, 0, 1)

        elif mode == "Saturation":
            if img.ndim == 2:
                return img  # grayscale, no-op
            img8 = (img * 255).astype(np.uint8)
            hsv  = cv2.cvtColor(img8, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * val, 0, 255)
            out8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            return out8.astype(np.float32) / 255.0

        return img


class PhotoAdjustNode(BaseNode):
    """
    Photo Adjust
    ------------
    Quick one-stop adjustment node — the equivalent of the basic sliders in
    Lightroom or Camera Raw.  All controls are independent and stack in order:
    Exposure → Contrast → Brightness → Saturation → Hue Shift.

    CONTROLS:
      Exposure    Multiply (like the camera exposure dial).
                  1.0 = unchanged.  2.0 = one stop up.  0.5 = one stop down.

      Contrast    Stretch values away from 0.5.
                  1.0 = unchanged.  >1 = punchy.  <1 = flat/milky.

      Brightness  Flat additive offset applied after contrast.
                  0.0 = unchanged.  Positive = lighter.  Negative = darker.

      Saturation  Multiplies colour vividness (HSV S channel).
                  1.0 = unchanged.  0 = greyscale.  >1 = oversaturated.

      Hue Shift   Rotates all hues by this many degrees (-180 to +180).
                  0 = unchanged.

    TIPS:
      - Ctrl+Click any slider to type an exact value.
      - Bypass checkbox passes the image through completely untouched.
      - Chain with a Frame Ramp node upstream to animate these values
        across a shoot.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.exp_id     = dpg.generate_uuid()
        self.con_id     = dpg.generate_uuid()
        self.brt_id     = dpg.generate_uuid()
        self.sat_id     = dpg.generate_uuid()
        self.hue_id     = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Photo Adjust")
            dpg.add_separator()
            dpg.add_slider_float(label="Exposure",   tag=self.exp_id,
                                 default_value=1.0, min_value=0.0, max_value=4.0,  width=150)
            dpg.add_slider_float(label="Contrast",   tag=self.con_id,
                                 default_value=1.0, min_value=0.0, max_value=4.0,  width=150)
            dpg.add_slider_float(label="Brightness", tag=self.brt_id,
                                 default_value=0.0, min_value=-1.0, max_value=1.0, width=150)
            dpg.add_separator()
            dpg.add_slider_float(label="Saturation", tag=self.sat_id,
                                 default_value=1.0, min_value=0.0, max_value=4.0,  width=150)
            dpg.add_slider_float(label="Hue Shift",  tag=self.hue_id,
                                 default_value=0.0, min_value=-180.0, max_value=180.0, width=150)

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Adjusted Out")

    def process(self, img):
        if img is None:
            return None
        if self.is_bypassed():
            return img

        out = np.clip(img, 0.0, 1.0).astype(np.float32)

        exp = float(dpg.get_value(self.exp_id))
        con = float(dpg.get_value(self.con_id))
        brt = float(dpg.get_value(self.brt_id))
        sat = float(dpg.get_value(self.sat_id))
        hue = float(dpg.get_value(self.hue_id))

        # Exposure
        if exp != 1.0:
            out = np.clip(out * exp, 0, 1)

        # Contrast (pivot at 0.5)
        if con != 1.0:
            out = np.clip((out - 0.5) * con + 0.5, 0, 1)

        # Brightness
        if brt != 0.0:
            out = np.clip(out + brt, 0, 1)

        # Saturation / Hue Shift — work in HSV
        if sat != 1.0 or hue != 0.0:
            if out.ndim == 3:
                out8 = (out * 255).astype(np.uint8)
                hsv  = cv2.cvtColor(out8, cv2.COLOR_RGB2HSV).astype(np.float32)
                if hue != 0.0:
                    hsv[:, :, 0] = (hsv[:, :, 0] + hue / 2.0) % 180.0
                if sat != 1.0:
                    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
                out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

        return out


# ─────────────────────────────────────────────────────────────────────────────
# Rotate / Flip
# ─────────────────────────────────────────────────────────────────────────────

class RotateFlipNode(BaseNode):
    """
    Rotate / Flip
    -------------
    Rotates or flips the image.

    90° / 180° / 270°  — lossless snap rotations (no interpolation).
    Flip H / Flip V / Flip Both — mirror axes, also lossless.
    Arbitrary           — rotate by any angle.  'Expand Canvas' grows the
                          output to fit the full rotated frame with no
                          clipping.  'Crop to Original' keeps the original
                          dimensions and fills empty corners with black.
    """

    def build_ui(self):
        self.input_id   = dpg.generate_uuid()
        self.output_id  = dpg.generate_uuid()
        self.mode_id    = dpg.generate_uuid()
        self.arb_grp_id = dpg.generate_uuid()
        self.angle_id   = dpg.generate_uuid()
        self.expand_id  = dpg.generate_uuid()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Image In")

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Rotate / Flip")
            dpg.add_combo(
                ["90° CW", "90° CCW", "180°", "Flip H", "Flip V", "Flip Both", "Arbitrary"],
                default_value="90° CW", width=150, tag=self.mode_id
            )
            with dpg.group(tag=self.arb_grp_id, show=False):
                dpg.add_slider_float(label="Angle", default_value=0.0,
                                     min_value=-180.0, max_value=180.0,
                                     width=150, tag=self.angle_id)
                dpg.add_checkbox(label="Expand Canvas",
                                 default_value=True, tag=self.expand_id)
                dpg.add_text("  Expand = no cropping",
                             color=[120, 120, 120, 200])

        self.add_bypass_control()

        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Image Out")

    def _on_mode_change(self):
        dpg.configure_item(self.arb_grp_id,
                           show=(dpg.get_value(self.mode_id) == "Arbitrary"))

    def process(self, input_image):
        if input_image is None:
            return None
        if self.is_bypassed():
            return input_image

        mode = dpg.get_value(self.mode_id)
        img  = np.clip(input_image, 0.0, 1.0).astype(np.float32)

        if mode == "90° CW":
            return np.rot90(img, k=-1).copy()
        if mode == "90° CCW":
            return np.rot90(img, k=1).copy()
        if mode == "180°":
            return np.rot90(img, k=2).copy()
        if mode == "Flip H":
            return np.fliplr(img).copy()
        if mode == "Flip V":
            return np.flipud(img).copy()
        if mode == "Flip Both":
            return np.flipud(np.fliplr(img)).copy()

        # Arbitrary rotation
        angle  = float(dpg.get_value(self.angle_id))
        expand = dpg.get_value(self.expand_id)
        h, w   = img.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M      = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

        if expand:
            cos    = abs(M[0, 0])
            sin    = abs(M[0, 1])
            new_w  = int(h * sin + w * cos)
            new_h  = int(h * cos + w * sin)
            M[0, 2] += new_w / 2.0 - cx
            M[1, 2] += new_h / 2.0 - cy
            out_size = (new_w, new_h)
        else:
            out_size = (w, h)

        return cv2.warpAffine(img, M, out_size,
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0).astype(np.float32)