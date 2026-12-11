# Studio Discoveries & Field Notes
*A personal log of experiments, observations, and ideas*

---

## How to Use This File

Write here as you work. Doesn't need to be formal — notes, reactions, settings that worked, things that surprised you. We'll review it together and it becomes the source for new tools, adjustments, and refinements.

**Format suggestion per entry:**
- **Date**
- **What I tried** (which nodes, rough chain)
- **What I noticed** (the effect, what was interesting or broken)
- **Settings that mattered** (sliders, modes)
- **Ideas it sparked**

---

## Contact Sheet Work (Pre-Patch History)

Before this patch, you were exploring **photography proofs / contact sheets** — building composite views of sequences to compare frames side by side. The **Contact Sheet Recorder** node (`Compositing > Contact Sheet Recorder`) now exists and takes two inputs (Before + After) to build a grid of comparisons. Worth revisiting with the new tool.

---

## Discoveries

*(Newest at the top)*

---

### Headless Batch Runner — 468 Frames in 72 Seconds
**Date:** 2026-07-23
**Status:** Working — `run_headless.py` is in the studio folder

**The discovery:** The pipeline can run with no window at all. DearPyGui lets you create a context and run all the node processing without ever showing a screen. Output images save exactly the same way they would in the GUI batch export.

**Performance numbers (Apple Silicon Mac):**
- 3 pipelines × 156 fern frames = **468 frames in ~72 seconds** running in parallel
- About **0.3–0.5 seconds per frame** depending on pipeline complexity
- Coral CA (most expensive — has CellularAutomaton) ran at ~0.46s/frame
- EdgeScroll and MaskStack chains ran at ~0.29–0.33s/frame
- All three ran simultaneously with zero interference between them

**Why it matters:** You can queue overnight runs of multiple pipeline settings against the same footage and review everything the next morning in `review_studio.py`. Set it up before bed, wake up to 3–5 different styled outputs.

**How to run it:**
```bash
# From the Digital_Sculpture_Studio/ folder:
python run_headless.py my_workspace.json

# Partial range to test first:
python run_headless.py my_workspace.json --start 0 --end 20

# Run three in parallel:
python run_headless.py fern_coral_ca.json &
python run_headless.py fern_edge_scroll.json &
python run_headless.py fern_max_accum.json &
wait
```

**Output goes to:** `output_data/images/<name>_<timestamp>_seq/`
Each run gets a new folder — no overwriting.

**Then review with:** `python review_studio.py` — load those folders into panels, scrub all three simultaneously.

---

### Pin Index Rule — Nodes With "Reset on Batch" Push Output to Pin 4
**Date:** 2026-07-23
**Context:** Found while building workspace JSON files for the fern experiments

When the session manager reconstructs links from a saved workspace JSON, it finds pins by counting `node_attribute` items on each node. Adding more controls shifts the output pin index:

- **Bypass only** → output at pin index **3** (input=0, params=1, bypass=2, output=3)
- **Bypass + Reset-on-Batch** → output at pin index **4** (input=0, params=1, bypass=2, batch_reset=3, output=4)

**Nodes at pin 4** (have both bypass + batch reset): `EdgeMagAccumulatorNode`, `GroupedBlendNode`, `EdgeScrollNode`, `MaskStackNode`, `MaxAccumulatorNode`

**Nodes at pin 3** (bypass only): `CropNode`, `BilateralFilterNode`, `MorphNode`, `TimeFeedbackNode`, `InvertNode`, `AutoThresholdNode`

**ImageSequenceNode output is at pin 0** — it has no input pin, so the output is first.

This only matters if you're hand-editing workspace JSON files. In the GUI the node editor handles it automatically.

---

### Fern Timelapse Experiments — Three Styles Run Headless
**Date:** 2026-07-23
**Source footage:** `/Users/tomlapann/Desktop/2026-04-20_23-07-35_timelapse` (156 frames)
**Workspace files:** `fern_coral_ca.json`, `fern_edge_scroll.json`, `fern_max_accum.json`
**Output:** `output_data/images/fern_coral_ca_*_seq/`, `fern_edge_scroll_*_seq/`, `fern_max_accum_*_seq/`

These are the "Work Flows I Like" pipelines from previous work re-run on fresh fern footage to see how the same pipeline reads on a different subject. The coral CA in particular might be interesting since fern fronds have a structural similarity to coral growth patterns.

---

### Spatiotemporal Coherence — Tracking Without IDs
**Date:** March 26, 2026
**Status:** Idea — not yet tested

**The core insight:**
You don't need to identify individual bubbles explicitly. Instead, use *color as time depth* and *spatial color coherence as identity*. A bubble moving smoothly produces a smooth color gradient along its path in the Temporal Color Map — that gradient IS its identity. Crossovers self-signal as color discontinuities in the local neighborhood.

**Foreground / midground / background:**
Because the color encodes time (early = one hue, late = another), objects that appear later are naturally "in front" in color-time space. A new bubble crossing an old path creates a color jump — you can reason: "discontinuity here = new foreground event, don't connect this edge to the old path."

**Tracing continuity backward:**
Follow the color gradient backward through the spectrum to reconstruct the path. No ID required — the path is the identity.

**Crossover handling:**
Temporal Variance outputs bright pixels exactly where things changed unexpectedly — which is exactly where crossovers happen. Multiplying the Temporal Color Map by an inverted Temporal Variance image suppresses the ambiguous zones and leaves clean trajectories.

**The chain to test:**
```
Image Seq → Edge Engine (Laplacian)
                 ├→ Temporal Color Map (buffer 20–30)  ──────────────────┐
                 └→ Temporal Variance (same buffer)  → invert → Hybrid Logic (Multiply) → Point Cloud
```
Result: time-colored edge paths with crossover zones darkened/removed — honest geometry that says "I don't know whose edge this is here" at ambiguous spots.

**Why this is better than explicit blob tracking:**
- Handles partial occlusions gracefully
- No threshold to tune for "is this the same bubble?"
- Continuous rather than discrete — works on any shape, not just circles
- Crossovers are handled by physics: new foreground = new color = detectable discontinuity

---

### Temporal Color Map as Edge Continuity Guide for Remeshing
**Date:** March 26, 2026
**Status:** Idea — not yet tested (see Spatiotemporal Coherence entry above for the more developed version)
**Chain (proposed):** `Image Sequence → Edge Engine (Laplacian) → Temporal Color Map → [compare against] → Point Cloud / Remesh`

**The idea:**
When remeshing a point cloud from image sequences, edge placement shifts frame to frame — the mesh "flickers" because the edge detector finds slightly different positions each frame. Temporal Color Map could solve this by revealing which edges are *consistent across time* vs which are noise.

- A stable edge = same position in many frames = one dominant color in the color map (the hue barely shifts)
- A flickering edge = moves around = many colors blended = muddy/washed out region
- A moving object edge = smooth color gradient = clean arc of the motion path

**The hypothesis:**
If you use the Temporal Color Map output as the *color input* to the Point Cloud node (not the geometry input), the resulting PLY file would have color-coded geometry where:
- Consistent edges = strong single hue
- Noise/flicker = desaturated/grey
- Motion arcs = smooth color gradient along the arc

You could then filter or threshold in Blender/MeshLab by color to keep only the high-confidence geometry.

**What to try:**
1. `Image Seq → Edge Engine (Laplacian, Val1=255, Val2=25, Pre-Blur=1) → Temporal Color Map` — preview this first, look for regions of consistent hue
2. Use that as the **color input** to Point Cloud, with a clean binary edge mask as the **geometry input**
3. Export PLY and examine in Blender — select by vertex color to isolate stable vs unstable regions
4. Try buffer sizes 15, 30, 60 and compare edge stability at each

**Related nodes already proven:** Laplacian + Distance Field + Edge Accumulator chain (see entry below)

---

### Laplacian → Distance Field → Edge Accumulator — The Super Mask Chain
**Date:** March 26, 2026
**Chain:** `Image Sequence → Edge Engine (Laplacian) → Distance Field → Edge Mag Accumulator → Viewer`

**What I noticed:**
- Edge Engine in **Laplacian** mode with Val1=255, Val2=25 + Pre-Blur=1–2 has incredible edge-finding ability with no lag. Increasing Val2 gets more midtones (useful on dark-background images).
- Feeding that into **Distance Field** with Threshold ~0.04, Normalize ON, Invert ON = extremely crisp, clean silhouettes with a glowing inset edge.
- Non-normalized version also interesting — different character.
- That signal into **Edge Mag Accumulator** produces a very cool mask immediately — the combo already generates sophisticated results with just 3 nodes.

**Batch behavior of Edge Accumulator:**
- Reset accumulator, then run a batch → gestural, painterly line quality.
- Increase accumulator parameters → stationary objects burn in more, motion is more easily erased.
- 0.9 sub factor = cool smudge effect.
- Raising Add Factor helps overwrite but the image gets dark — needs balancing.
- Balancing Add/Sub carefully gives more contrast.

**Ideas sparked:**
- Time-based modulation of the accumulator — like a frequency/sine wave driving the Add or Sub factor. Would create rhythmic pulsing in what gets accumulated.
- A "delay" control so the accumulation has an internal tempo.

---

### Optical Flow — Color as Motion Direction
**Date:** March 26, 2026
**Chain:** `Image Sequence (or Video) → Optical Flow → Viewer`

**What I noticed:**
- Color mode is stunning — it bundles objects (e.g. individual bubbles) and the hue stays consistent as each object moves. Feels like an aura or force field around moving things.
- Colors are a bit flickery frame to frame — interesting artistically but not great for data analysis.
- **Flow Scale 3 (default)** is great. 6.2 shows very little visible change. **16.9 feels like a raised edge threshold** — more crisp, more separation between regions.
- **Magnitude B&W mode** is very clean and crisp at isolating what's moving. Does NOT isolate objects by color. At low-motion scenes, brightness turns large areas grey even at scale 3. Clean but needs a threshold.
- B&W mode confirms what color mode shows — useful for generating a motion mask.

**Ideas sparked:**
- A threshold control on Magnitude B&W mode so small/slow movement is cut to black (reduces the grey-area noise problem).
- Try Optical Flow output → Distance Field → Point Cloud for motion-as-3D-geometry.

---

## Ideas Backlog
*(Quick ideas to try later — doesn't need a full entry)*

- **[PRIORITY]** Spatiotemporal coherence tracking — color gradient as identity, Temporal Variance as crossover detector — full chain in Discoveries above
- Try: Optical Flow (Magnitude B&W) → Distance Field → Point Cloud
- Try: Temporal Color Map → Point Cloud (time as height or color)
- Try: Temporal Variance → Edge Mag Accumulator (motion areas accumulate more)
- Sine wave / frequency modulation of accumulator Add/Sub factors (new node idea — see below)

---

## Adjustments Requested
*(Bug reports and things that felt wrong — tracked for fixes)*

| # | Issue | Status |
|---|-------|--------|
| 1 | Image Sequence: typing in text box fights with node selection | Fixed (Browse button) |
| 2 | Image Sequence: no play/rate control | Fixed (PLAY + rate combo) |
| 3 | Studio Hub: Save Workspace button may save to wrong folder | Investigating |
| 4 | Studio Hub: Batch Export didn't run (checkpoint worked fine) | Investigating |
| 5 | Studio Hub / nodes: can't change Name text field easily (DPG focus bug) | Investigating |
| 6 | Viewer image too small — want bigger preview or higher zoom range | Fix planned |

---

## New Node Ideas
*(Effects you want that don't exist yet)*

---

### [PRIORITY] Blob Tracker Node
**The problem it solves:**
Current tools see bubbles as anonymous — each frame is a fresh observation with no memory. When remeshing, the geometry has no way to know "bubble A at frame 10 = bubble A at frame 1" so it jumps to the nearest blob, which is often wrong. Temporal Color Map can't show clean individual trajectories because all blobs share the same color logic.

**What it would do:**
1. Detect blobs each frame (same as Blob Detector — using HoughCircles)
2. Compare positions to the previous frame's tracked blobs
3. Use nearest-neighbor matching: *which previous blob is closest to each new blob?* If within a max-distance threshold → same ID, same color
4. If a new blob appears with no match → new ID, new color assigned
5. If an old track disappears → hold it for a few frames (grace period) before retiring it
6. **Output:** image with each blob drawn in its persistent color (hue = identity)

**Why this unlocks everything else:**
- Feed the color-coded output into **Temporal Color Map** → each bubble's trajectory is a clean color arc, not a muddy blend
- Feed into **Point Cloud** color input → geometry separates correctly by bubble identity in Blender
- Feed into **Image Exporter** (batch) → sequence of frames where each bubble has a consistent color = directly usable for remeshing workflows

**Parameters it would need:**
- Min/Max Radius (same as Blob Detector)
- Max Match Distance — how far a blob can move between frames and still be considered the same object (in pixels)
- Grace Period — how many frames a "lost" track persists before its ID is retired
- Draw Mode — Circles only / Filled / Color ID mask (solid color fill, no original image)
- Max Tracks — cap the number of simultaneous tracked blobs

**Suggested menu location:** Vision > Blob Tracker (sits alongside Blob Detector)

---

### Accumulator Modulator
Drive the Add/Sub/Decay parameters of an accumulator with a time-based signal (sine wave, square wave, random). Creates rhythmic pulsing in what gets accumulated. Could be a separate "modulator" node that outputs a 0–1 value, connected to parameter inputs on other nodes.

### Motion Threshold
Threshold layer specifically for Optical Flow Magnitude output, to cut the "grey noise" from slow-moving areas to pure black/white.

