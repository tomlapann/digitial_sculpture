# Digital Sculpture Studio — User Guide
*Last updated: March 2026*

---

## What Is This?

A node-based visual processing tool. You connect boxes (nodes) together with wires. Images flow left → right through the wires. The result appears in a viewer node on the right.

Think of it like a signal chain on a synthesizer — each node does one thing to the image, and you chain them to build effects.

---

## How to Use the App

### Opening the App
Run `app.py`. A window appears with a menu bar at the top and an empty canvas below.

### Adding Nodes
Use the menu bar:
- **Inputs** — where your footage comes from
- **Vision** — single-image processing tools
- **Compositing** — tools that build up effects over time (the good stuff)
- **Outputs** — viewers and file savers

### Connecting Nodes
Drag from a node's **right-side dot** (output) to another node's **left-side dot** (input). A wire appears. Images now flow through.

### Deleting
Click a node or wire to select it (turns yellow), then press **Delete** or **Backspace**.

### Saving Your Work
- **System > Save Workspace (JSON)** — saves your node layout
- **System > Load Workspace (JSON)** — restores it next session
- The **Studio Hub** output node also has save/checkpoint buttons built in

### Force Refresh
If the image looks stale, use **System > Force Refresh**.

### Enable/Disable Processing
**System > Enable Processing** (checkbox) — turn the whole pipeline on/off for tuning sliders without re-running everything.

---

## All Nodes — Quick Reference

### INPUTS

| Node | Menu | What It Does |
|------|------|--------------|
| **Pattern Gen** | Inputs > Pattern Gen | Generates test patterns (checkerboard, noise, etc). Good for testing without a video. |
| **Video File** | Inputs > Video File | Loads an `.mp4` or `.mov`. Has play/pause, a scrub slider, and batch export controls. |
| **Image Sequence** | Inputs > Image Sequence | Loads a folder of numbered images as a sequence. Scrub through them like a video. |

---

### VISION (single-frame processing)

| Node | Menu | What It Does |
|------|------|--------------|
| **Crop Tool** | Vision > Crop Tool | Cuts a region of the image. All values are 0.0–1.0 (normalized), so it works at any resolution. |
| **Edge Engine** | Vision > Edge Engine | Detects edges. Modes: Canny (clean lines), Sobel (gradients), Laplacian (roughness), Morph Gradient (outlines), Median Blur (despeckle). |
| **Hybrid Logic (Math)** | Vision > Hybrid Logic | Mixes two images together. Modes: Add, Subtract, Multiply, Screen, Max, Min, Average. Has three inputs (A, B, optional C). |
| **Morphology** | Vision > Morphology | Dilate (expand bright areas), Erode (shrink bright areas), or Blur. Controls how "thick" or "thin" features are. |
| **Auto-Exposure** | Vision > Auto-Exposure | Thresholds the image automatically based on its average brightness. "Hard Cutoff" mode lets you set it manually. |
| **Time Ghost** | Vision > Time Ghost | Blends the current frame with a memory of previous frames. Higher ghosting = longer trails. "Freeze Trail" locks the memory. |
| **Blob Detector** | Vision > Blob Detector | Finds circles/blobs. Draws cyan rings around detected blobs. Control min/max radius and brightness threshold. |
| **Distance Field** | Vision > Distance Field | Takes a B&W mask and outputs a gradient — pixels near edges are dark, pixels deep inside shapes are bright. Great for 3D depth on flat silhouettes. |

All Vision nodes have a **Bypass** checkbox — tick it to pass the image through unchanged (useful for A/B testing).

---

### COMPOSITING (temporal / multi-frame effects)

These are the "painting over time" tools — they accumulate, blend, or measure change across many frames.

| Node | Menu | What It Does |
|------|------|--------------|
| **Decay Accumulator** | Compositing > Decay Accumulator | Blends ALL incoming frames into one image using exponential decay. High decay (0.95) = long memory, smooth result. Low decay (0.5) = fast blend, recent frames dominate. Starts from BLACK. |
| **Edge Mag Accumulator** | Compositing > Edge Mag Accumulator | Accumulates frames weighted by edge strength. Edge pixels add MORE. Bright pixels add, dark pixels subtract. Builds up a high-contrast composite of where edges appeared. |
| **Max Brightness Accumulator** | Compositing > Max Brightness Accumulator | Keeps the BRIGHTEST value seen at each pixel across all frames. Like long-exposure photography — whatever glowed brightest stays. |
| **Brightness Stacker** | Compositing > Brightness Stacker | Stacks a limited number of frames, only adding pixels that are brighter than average. Dampening controls how aggressively dim pixels are suppressed. |
| **Optical Flow** | Compositing > Optical Flow | Measures pixel motion between frames. Color mode: hue = direction, brightness = speed. B&W mode: bright = moving, dark = still. |
| **Temporal Variance** | Compositing > Temporal Variance | Buffers N frames and computes how much each pixel changes. Bright = lots of change (moving things). Dark = stable background. Like a motion heatmap. |
| **Temporal Color Map** | Compositing > Temporal Color Map | Colors frames by age — early frames get one color, late frames get another. Shows WHEN things happened as color. |
| **Frame Filter** | Compositing > Frame Filter | Removes frames that are too similar to the previous one (based on % of changed pixels). Helps skip duplicates or near-identical frames. |
| **Grouped Blend** | Compositing > Grouped Blend | Buffers N frames into a group, blends them together (only including pixels that changed), then outputs one image per group. |
| **Edge Scroll Composite** | Compositing > Edge Scroll Composite | A scrolling canvas that paints incoming frames onto it, shifted by edge strength. Creates a scrolling streak painting. |
| **Mask Stack** | Compositing > Mask Stack | Accumulates a B&W mask over time — adds bright pixels, subtracts dark ones. Can dilate/erode the accumulated result. |
| **Random Tile Blend** | Compositing > Random Tile Blend | Breaks the image into randomly-sized tiles and reassembles them as a mosaic. Each frame produces a fresh random tiling. |
| **Color Mask** | Compositing > Color Mask | Selects pixels that match a target color (by hue/saturation/value distance). Outputs a mask. Can be inverted. |
| **Sequential Stitch** | Compositing > Sequential Stitch | Samples a horizontal slice from each frame and stacks them vertically into a panoramic composite (slit-scan style). |
| **Contact Sheet Recorder** | Compositing > Contact Sheet Recorder | Records before/after pairs. Takes two inputs (Before, After) and builds a grid showing side-by-side comparisons. |

---

### OUTPUTS

| Node | Menu | What It Does |
|------|------|--------------|
| **Studio Hub** | Outputs > Studio Hub (viewer + save) | The main output node. Preview, save single frames, save checkpoints (image + workspace JSON together), run batch exports across a frame range. |
| **Viewer** | Outputs > Viewer | Lightweight preview only. No save controls. Useful for monitoring a mid-chain signal. |
| **Image Exporter** | Outputs > Image Exporter | Saves images to disk automatically during batch runs. Set a folder and filename prefix. |
| **CSV Point Exporter** | Outputs > CSV Point Exporter | Exports pixel coordinates as CSV data for use in other tools. |
| **Pixel → Point Cloud** | Outputs > Pixel → Point Cloud | Converts the image into 3D geometry. Brightness = height. Connect a color source for RGB point colors. |
| **PLY Exporter** | Outputs > PLY Exporter | Saves the point cloud geometry as a `.ply` file for Blender, MeshLab, etc. |

---

## Batch Export (Running Through All Frames)

1. Add a **Video File** or **Image Sequence** node
2. Add a **Studio Hub** or **Image Exporter** node
3. Build your processing chain in between
4. On the Studio Hub, set **Start**, **End**, and **Step** frame numbers
5. Click **RUN BATCH >**

The pipeline steps through every frame automatically and saves an image for each one.

---

## Temporal Painting Recipes

These are chains that build up images over time — the "painting" effects from your old Processing sketches.

---

### Recipe 1: Ghost Trail / Motion Smear
*Long exposure look — moving things leave a glowing trail*

```
Video File → Time Ghost → Studio Hub
```
- **Ghosting Amount**: 0.7–0.9 for long trails, 0.3–0.5 for short ones
- "Freeze Trail" freezes the current ghost while you study it
- Click "Reset Memory" to start fresh

**Variation**: Put an **Edge Engine** before Time Ghost to make only edges ghost.

---

### Recipe 2: Long Exposure / Light Painting
*Everything bright that ever appeared stays visible*

```
Video File → Max Brightness Accumulator → Studio Hub
```
- Hit "Reset" then run a batch to rebuild from scratch
- Adjust **Gamma** to brighten or darken the result
- Use **Add/Sub** buttons to manually push brightness up or down

**Variation**: Add a **Color Mask** before it to only accumulate pixels of a specific color.

---

### Recipe 3: Temporal Color Map (Time As Color)
*See when things happened — early events = one color, late events = another*

```
Video File → Temporal Color Map → Studio Hub
```
- **Buffer Size**: 20 frames captures a 2/3-second window at 30fps
- Set **Early Color** (e.g. deep blue) and **Late Color** (e.g. bright orange)
- **Max (Lightest wins)** mode is cleaner; **Add (Accumulate)** mode is more saturated
- Feed this into **Pixel → Point Cloud** to get geometry where color = time

---

### Recipe 4: Motion Heatmap
*Where did things move most? Bright = lots of change*

```
Video File → Temporal Variance → Studio Hub
```
- **Buffer Size**: 10–30 frames
- **Boost**: raise this until you can see the motion clearly (try 5–15)
- Works great fed into **Auto-Exposure** to push the threshold
- Feed into **Point Cloud** and you get geometry shaped by motion intensity

---

### Recipe 5: Optical Flow Painting
*Color-code motion direction — psychedelic flow visualization*

```
Video File → Optical Flow → Studio Hub
```
- Default **Color (HSV flow)** mode: hue = direction, brightness = speed
- Raise **Flow Scale** (3–10) to make slow motion visible
- Switch to **Magnitude (B&W)** and feed it into **Max Accumulator** to paint a motion trail where only the fastest pixels show

---

### Recipe 6: Edge Painting (Accumulated Edges)
*Build a composite image from edge structure across many frames*

```
Video File → Edge Engine → Edge Mag Accumulator → Studio Hub
```
- Set Edge Engine to **Canny (Clean Lines)** for sharp results
- On Edge Mag Accumulator, lower **Threshold** (0.1–0.2) to let more pixels in
- Raise **Edge Boost** (10–15) to make edge pixels dominate the composite
- Reset, run batch, watch it build up frame by frame

---

### Recipe 7: Slit-Scan / Time Panorama
*Stack a slice of each frame into a scrolling panoramic image*

```
Video File → Sequential Stitch → Studio Hub
```
- **Sample Y**: which horizontal row to sample from (0.0 = top, 0.5 = middle, 1.0 = bottom)
- **Section Height**: how many pixels tall each slice is
- **Canvas Height**: total height of the output panorama
- Run a batch and watch the panorama build up from left to right

---

### Recipe 8: Temporal Painting (Glowing Accumulation)
*The signature "all frames merged" look*

```
Video File → [optional: Edge Engine or Color Mask] → Decay Accumulator → Studio Hub
```
- Start with **Decay Factor: 0.90**
- Click "Reset to Black", then run batch
- Higher decay = earlier frames stay brighter, more balanced result
- Lower decay = recent frames dominate, earlier ones fade away

**Variation — add color back**:
```
Video File ──→ [processing] ──→ Decay Accumulator → Hybrid Logic (Screen) → Studio Hub
         └──────────────────────────────────────────────────────────────┘
         (wire raw video also into the B input of Hybrid Logic)
```
The Screen blend will add the original color back on top of the accumulation.

---

## Tips & Tricks

- **Accumulator nodes remember state** — if the image looks wrong, hit their Reset button before running a new batch
- **Bypass checkboxes** — quickly toggle a node on/off to A/B compare the effect
- **Multiple Viewers** — add extra Viewer nodes to monitor the signal at different points in the chain (before and after a filter, for example)
- **Save Checkpoint** on the Studio Hub saves both the image AND your workspace JSON together — use this when you get a result you like so you can always recreate it
- **Minimap** — bottom right of the canvas shows a minimap of your node graph. Click and drag to navigate large graphs.
- **Keyboard shortcuts**: Delete / Backspace removes selected nodes and links

---

## Workflow for Exploring Effects

1. Add your footage: `Inputs > Video File`
2. Add a `Outputs > Studio Hub`
3. Wire them together directly — confirm you see the video
4. Insert processing nodes in between
5. When you find something good: **Save Checkpoint** on the Studio Hub
6. Keep experimenting — checkpoints let you go back to any saved result

