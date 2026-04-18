import dearpygui.dearpygui as dpg
import time
import os

# Absolute path to workspace.json, always next to app.py regardless of
# which directory the app is launched from.
_APP_DIR       = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_PATH = os.path.join(_APP_DIR, "workspace.json")

# IMPORTS
from studio_libs.base import BaseNode
from studio_libs.inputs.generators import PatternGenNode
from studio_libs.inputs.media import VideoLoaderNode, ImageSequenceNode
from studio_libs.processors.vision import MorphNode, AutoThresholdNode, TimeFeedbackNode, EdgeFinderNode, CropNode, BlobDetectorNode, ContourBlobNode, DistanceFieldNode, InvertNode, LevelsNode, BilateralFilterNode, DownsampleNode, UpscaleNode, OuterShellNode, ContourSampleNode, FrameCapNode, ShapeFillNode, PingPongNode
from studio_libs.processors.geometry import ImageToPointCloudNode
# RESTORED MATH IMPORT
from studio_libs.processors.math import ImageMathNode
# COMPOSITING TOOLS
from studio_libs.processors.compositing import EdgeMagAccumulatorNode, SnapshotContactSheetNode, DecayAccumulatorNode, ColorMaskNode, MaxAccumulatorNode, FrameFilterNode, BrightnessAccumulatorNode, SequentialStitchNode, GroupedBlendNode, EdgeScrollNode, MaskStackNode, RandomTileBlendNode, OpticalFlowNode, TemporalVarianceNode, TemporalColorMapNode, ColorApplyNode, ColorMaxAccumulatorNode, ColorDecayNode, MaskRemapNode, GuidedFilterNode, ParamAnimNode
from studio_libs.outputs.viewers import ImageViewerNode, StudioHubNode
from studio_libs.outputs.writers import PlyWriterNode, ImageExporterNode, CSVExporterNode, NormalPlyExporterNode, ContourMeshExporterNode
from studio_libs.session import SessionManager

dpg.create_context()
nodes = [] 
active_links = {} 
global_processing_enabled = True

# --- HELPERS ---
def force_pause():
    for n in nodes:
        if isinstance(n, VideoLoaderNode):
            dpg.set_value(n.play_id, False)

def is_video_playing():
    for n in nodes:
        if isinstance(n, VideoLoaderNode):
            if dpg.get_value(n.play_id): return True
    return False

def smart_refresh():
    if not is_video_playing():
        run_pipeline()

def force_refresh_once(sender=None, app_data=None):
    """Run one pipeline pass with _advancing=True so accumulators reprocess the current frame."""
    BaseNode._advancing = True
    run_pipeline()
    BaseNode._advancing = False

def reset_all_frames(sender=None, app_data=None):
    """Reset every loader back to frame 0."""
    for n in nodes:
        if hasattr(n, 'scrub_id'):
            try:
                dpg.set_value(n.scrub_id, 0)
            except Exception:
                pass
    smart_refresh()

def reset_all_accumulators(sender=None, app_data=None):
    """Clear internal state on every stateful/accumulator node."""
    for n in nodes:
        for method_name in ('reset', '_reset', 'reset_memory'):
            method = getattr(n, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass
                break
        n._last_output = None   # clear cache so viewer re-renders after reset
    smart_refresh()

def toggle_processing(sender, app_data):
    global global_processing_enabled
    global_processing_enabled = app_data
    run_pipeline()

def save_current_session(sender, app_data):
    manager = SessionManager()
    manager.save_session(WORKSPACE_PATH, nodes, active_links)

def _do_load_session(path):
    """Internal: load a workspace from any json path."""
    force_pause()
    class_map = {
        "PatternGenNode": PatternGenNode,
        "VideoLoaderNode": VideoLoaderNode,
        "ImageSequenceNode": ImageSequenceNode,
        "MorphNode": MorphNode,
        "AutoThresholdNode": AutoThresholdNode,
        "TimeFeedbackNode": TimeFeedbackNode,
        "EdgeFinderNode": EdgeFinderNode,
        "CropNode": CropNode,
        "ImageToPointCloudNode": ImageToPointCloudNode,
        "ImageMathNode": ImageMathNode,
        "EdgeMagAccumulatorNode": EdgeMagAccumulatorNode,
        "DecayAccumulatorNode": DecayAccumulatorNode,
        "ColorMaskNode": ColorMaskNode,
        "MaxAccumulatorNode": MaxAccumulatorNode,
        "FrameFilterNode": FrameFilterNode,
        "BrightnessAccumulatorNode": BrightnessAccumulatorNode,
        "SequentialStitchNode": SequentialStitchNode,
        "CSVExporterNode": CSVExporterNode,
        "GroupedBlendNode": GroupedBlendNode,
        "EdgeScrollNode": EdgeScrollNode,
        "MaskStackNode": MaskStackNode,
        "RandomTileBlendNode": RandomTileBlendNode,
        "SnapshotContactSheetNode": SnapshotContactSheetNode,
        "BlobDetectorNode": BlobDetectorNode,
        "ContourBlobNode": ContourBlobNode,
        "DistanceFieldNode": DistanceFieldNode,
        "InvertNode": InvertNode,
        "LevelsNode": LevelsNode,
        "BilateralFilterNode": BilateralFilterNode,
        "DownsampleNode": DownsampleNode,
        "UpscaleNode": UpscaleNode,
        "OuterShellNode": OuterShellNode,
        "ContourSampleNode": ContourSampleNode,
        "FrameCapNode": FrameCapNode,
        "ShapeFillNode": ShapeFillNode,
        "PingPongNode": PingPongNode,
        "ColorApplyNode": ColorApplyNode,
        "ColorMaxAccumulatorNode": ColorMaxAccumulatorNode,
        "ColorDecayNode": ColorDecayNode,
        "MaskRemapNode": MaskRemapNode,
        "GuidedFilterNode": GuidedFilterNode,
        "ParamAnimNode": ParamAnimNode,
        "OpticalFlowNode": OpticalFlowNode,
        "TemporalVarianceNode": TemporalVarianceNode,
        "TemporalColorMapNode": TemporalColorMapNode,
        "ImageExporterNode": ImageExporterNode,
        "ImageViewerNode": ImageViewerNode,
        "StudioHubNode": StudioHubNode,
        "PlyWriterNode": PlyWriterNode,
        "NormalPlyExporterNode": NormalPlyExporterNode,
        "ContourMeshExporterNode": ContourMeshExporterNode,
    }
    manager = SessionManager()
    global nodes, active_links
    new_nodes, new_links = manager.load_session(path, class_map)
    nodes = new_nodes
    active_links = new_links
    for n in new_nodes:
        if isinstance(n, StudioHubNode):
            n._session_getter = lambda: (nodes, active_links)
            dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
        if isinstance(n, ImageExporterNode):
            n._session_getter = lambda: (nodes, active_links)
        if isinstance(n, ParamAnimNode):
            n._session_getter = lambda: (nodes, active_links)
        if isinstance(n, ImageSequenceNode):
            dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
            n._node_getter = lambda: nodes
    smart_refresh()

def load_current_session(sender, app_data):
    """Load the default workspace.json (quick save slot)."""
    _do_load_session(WORKSPACE_PATH)

def _on_load_file_selected(sender, app_data):
    """File dialog callback — load whichever JSON the user picked."""
    path = app_data.get("file_path_name", "")
    if path and os.path.isfile(path):
        _do_load_session(path)

def load_session_from_file(sender, app_data):
    """Open a file picker so the user can load any saved workspace JSON."""
    with dpg.file_dialog(
        label="Open Workspace JSON",
        directory_selector=False,
        modal=True,
        width=600, height=400,
        callback=_on_load_file_selected,
        default_path=_APP_DIR,
    ):
        dpg.add_file_extension(".json", color=(0, 255, 0, 255))
        dpg.add_file_extension(".*")


def link_cb(sender, app_data):
    output_id, input_id = app_data
    link_id = dpg.generate_uuid()
    dpg.add_node_link(output_id, input_id, parent=sender, tag=link_id)
    active_links[link_id] = (output_id, input_id)
    smart_refresh()

def delink_cb(sender, app_data):
    dpg.delete_item(app_data)
    if app_data in active_links: del active_links[app_data]
    purge_orphaned_links()
    smart_refresh()

def purge_orphaned_links():
    """Remove any entry in active_links whose pins no longer exist in DPG.
    Called after any delete operation so ghost wires can't route stale data."""
    orphaned = [lid for lid, (out_id, in_id) in active_links.items()
                if not dpg.does_item_exist(out_id) or not dpg.does_item_exist(in_id)]
    for lid in orphaned:
        active_links.pop(lid)

def trigger_delete(sender=None, app_data=None):
    for link_id in dpg.get_selected_links("main_editor"):
        dpg.delete_item(link_id)
        if link_id in active_links: del active_links[link_id]
    for node_id in dpg.get_selected_nodes("main_editor"):
        dpg.delete_item(node_id)
        global nodes
        nodes = [n for n in nodes if n.node_id != node_id]
    purge_orphaned_links()
    smart_refresh()

def show_controls(sender=None, app_data=None):
    if dpg.does_item_exist("controls_window"):
        dpg.delete_item("controls_window")
    with dpg.window(label="Controls & Tips", tag="controls_window",
                    width=480, height=520, modal=False, no_scrollbar=False):
        dpg.add_text("NODE EDITOR NAVIGATION", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Pan canvas          Middle-click drag  or  Space + Left drag")
        dpg.add_text("Zoom in / out       Scroll wheel")
        dpg.add_text("Box select nodes    Left drag on empty canvas")
        dpg.add_text("Move node           Left drag the node title bar")
        dpg.add_text("Select node         Left click title bar")
        dpg.add_text("Minimap             Bottom-right corner — drag to pan")
        dpg.add_separator()
        dpg.add_text("CONNECTIONS", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Connect nodes       Drag from output pin to input pin")
        dpg.add_text("Disconnect link     Right-click on a link  or  drag off pin")
        dpg.add_separator()
        dpg.add_text("SLIDER PRECISION", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Type exact value    Ctrl + Click any slider")
        dpg.add_text("Fine drag           Hold Shift while dragging (10x slower)")
        dpg.add_text("Fast drag           Hold Alt while dragging (10x faster)")
        dpg.add_separator()
        dpg.add_text("KEYBOARD SHORTCUTS", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Duplicate node      Select node title bar, then Cmd+D  or  Edit menu")
        dpg.add_text("Delete node         Select node, then Delete or Backspace")
        dpg.add_separator()
        dpg.add_text("PLAYBACK & BATCH", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Play frames         Tick PLAY on Image Sequence node")
        dpg.add_text("Batch save frames   RUN BATCH > on Image Sequence node")
        dpg.add_text("                    (Image Exporter must be connected +")
        dpg.add_text("                     Batch Enabled checked)")
        dpg.add_text("Save From Frame     Skip early frames — only save from N")
        dpg.add_text("Reset accumulators  [ Reset All ] in menu bar")
        dpg.add_text("Reset frame pos     [ Reset Frame ] in menu bar")
        dpg.add_separator()
        dpg.add_text("SAVING", color=(255, 200, 80))
        dpg.add_separator()
        dpg.add_text("Quick save          System > Save Workspace (JSON)")
        dpg.add_text("Quick load          System > Load Workspace (JSON)")
        dpg.add_text("Load from file      System > Load Workspace from File...")
        dpg.add_text("Batch auto-saves    settings.json saved alongside frames")
        dpg.add_separator()
        dpg.add_button(label="Close", width=80,
                       callback=lambda: dpg.delete_item("controls_window"))

def trigger_duplicate():
    """Duplicate selected nodes — spawns a copy offset by 30px with the same settings."""
    from studio_libs.session import SessionManager
    mgr = SessionManager()
    selected_ids = dpg.get_selected_nodes("main_editor")
    for node_id in selected_ids:
        target = next((n for n in nodes if n.node_id == node_id), None)
        if target is None:
            continue
        values = {}
        mgr._scan_node_values(target.node_id, values)
        old_pos = dpg.get_item_pos(target.node_id)
        new_pos  = [old_pos[0] + 30, old_pos[1] + 30]
        label    = dpg.get_item_label(target.node_id)
        new_node = target.__class__(label, new_pos)
        mgr._restore_node_values(new_node.node_id, values)
        nodes.append(new_node)
    if selected_ids:
        smart_refresh()

def _make_batch_cb(node):
    """Return a callback that runs a batch for the given node."""
    def _cb(sender=None, app_data=None):
        execute_batch(node)
    return _cb

def execute_batch(batch_node):
    start = dpg.get_value(batch_node.batch_start_id)
    end   = dpg.get_value(batch_node.batch_end_id)
    step  = dpg.get_value(batch_node.batch_step_id)
    has_status = hasattr(batch_node, 'batch_status_id')

    # Reset exporters so each batch run writes to a new folder
    exporters = [n for n in nodes if isinstance(n, ImageExporterNode)]
    for n in exporters:
        n._seq_folder = None

    # Reset PLY writers — clear per-frame batch folder and accumulation buffer
    for n in nodes:
        if isinstance(n, PlyWriterNode):
            n.batch_folder  = None
            n._accum_chunks = []
            dpg.set_value(n.frames_id, "Frames: 0")
            dpg.set_value(n.count_id,  "Points: —")
            dpg.set_value(n.status_id, "Batch starting…")

    # Reset contour mesh exporters
    for n in nodes:
        if isinstance(n, ContourMeshExporterNode):
            n._frame_data = []
            dpg.set_value(n.frames_id, "Frames: 0")
            dpg.set_value(n.status_id, "Batch starting…")

    print(f"--- BATCH: found {len(exporters)} Image Exporter(s) ---")
    for e in exporters:
        enabled = dpg.get_value(e.batch_id)
        print(f"    Exporter '{dpg.get_value(e.name_id)}': Batch Enabled = {enabled}")

    # Auto-save settings JSON into each exporter's output folder at batch start
    for e in exporters:
        if dpg.get_value(e.batch_id) and e._session_getter is not None:
            try:
                import time as _time
                from studio_libs.session import SessionManager
                name  = dpg.get_value(e.name_id)
                stamp = int(_time.time())
                base  = os.path.dirname(os.path.abspath(__file__))
                folder = os.path.join(base, "output_data", "images", f"{name}_{stamp}_seq")
                os.makedirs(folder, exist_ok=True)
                e._seq_folder = folder   # pre-set so _write_to_disk uses same folder
                json_path = os.path.join(folder, "settings.json")
                ns, lnks = e._session_getter()
                SessionManager().save_session(json_path, ns, lnks)
                print(f"  Settings saved → {json_path}")
            except Exception as _ex:
                print(f"  Could not save settings JSON: {_ex}")

    global global_processing_enabled
    was_enabled = global_processing_enabled
    global_processing_enabled = True
    frame_list = list(range(start, end + 1, step))
    total = len(frame_list)
    print(f"--- BATCHING {start} -> {end} ({total} frames) ---")
    BaseNode._advancing = True
    for i, frame_idx in enumerate(frame_list):
        if has_status:
            dpg.set_value(batch_node.batch_status_id, f"Frame {i+1}/{total}...")
        run_pipeline(force_frame_index=frame_idx)
    BaseNode._advancing = False
    global_processing_enabled = was_enabled

    # Auto-flush any PLY writers in Accumulate mode
    for n in nodes:
        if isinstance(n, PlyWriterNode) and dpg.get_value(n.accum_id) and dpg.get_value(n.auto_id):
            n._flush_accumulated()

    # Auto-flush contour mesh exporters
    for n in nodes:
        if isinstance(n, ContourMeshExporterNode) and dpg.get_value(n.batch_id):
            n._flush_mesh()

    if has_status:
        dpg.set_value(batch_node.batch_status_id, f"Done — {total} frames saved")
    print("--- DONE ---")

def run_pipeline(force_frame_index=None):
    try:
        _run_pipeline_inner(force_frame_index)
    except Exception:
        import traceback
        print(f"\n--- PIPELINE ERROR ---")
        traceback.print_exc()
        print(f"----------------------\n")

def _run_pipeline_inner(force_frame_index=None):
    # Defensive: wire session getter for any hub/exporter that lost it (e.g. after load)
    for n in nodes:
        if isinstance(n, (StudioHubNode, ImageExporterNode)) and n._session_getter is None:
            n._session_getter = lambda: (nodes, active_links)

    logic_map = {}
    for output_id, input_id in active_links.values():
        logic_map[input_id] = output_id

    stream = {}

    # 1. LOADERS
    for n in nodes:
        if isinstance(n, PatternGenNode):
            stream[n.output_id] = n.generate()
        if isinstance(n, VideoLoaderNode) or isinstance(n, ImageSequenceNode):
            stream[n.output_id] = n.get_frame(force_frame=force_frame_index)

    # 2. PROCESSORS
    for i in range(15):
        nodes_processed = 0
        for n in nodes:
            if isinstance(n, MorphNode) or isinstance(n, AutoThresholdNode) or isinstance(n, TimeFeedbackNode) or isinstance(n, EdgeFinderNode) or isinstance(n, CropNode) or isinstance(n, ImageMathNode) or isinstance(n, EdgeMagAccumulatorNode) or isinstance(n, DecayAccumulatorNode) or isinstance(n, SnapshotContactSheetNode) or isinstance(n, ColorMaskNode) or isinstance(n, MaxAccumulatorNode) or isinstance(n, FrameFilterNode) or isinstance(n, BrightnessAccumulatorNode) or isinstance(n, SequentialStitchNode) or isinstance(n, GroupedBlendNode) or isinstance(n, EdgeScrollNode) or isinstance(n, MaskStackNode) or isinstance(n, RandomTileBlendNode) or isinstance(n, BlobDetectorNode) or isinstance(n, ContourBlobNode) or isinstance(n, DistanceFieldNode) or isinstance(n, OpticalFlowNode) or isinstance(n, TemporalVarianceNode) or isinstance(n, TemporalColorMapNode) or isinstance(n, InvertNode) or isinstance(n, LevelsNode) or isinstance(n, BilateralFilterNode) or isinstance(n, ColorApplyNode) or isinstance(n, ColorMaxAccumulatorNode) or isinstance(n, ColorDecayNode) or isinstance(n, MaskRemapNode) or isinstance(n, GuidedFilterNode) or isinstance(n, DownsampleNode) or isinstance(n, UpscaleNode) or isinstance(n, OuterShellNode) or isinstance(n, ContourSampleNode) or isinstance(n, FrameCapNode) or isinstance(n, ShapeFillNode) or isinstance(n, PingPongNode) or isinstance(n, ParamAnimNode):
                
                if n.output_id in stream: continue
                
                if not global_processing_enabled:
                    if isinstance(n, (ImageMathNode, MaskRemapNode)):
                        src = logic_map.get(n.input_a_id)
                        val = stream.get(src)
                        if val is not None: stream[n.output_id] = val
                    else:
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if val is not None: stream[n.output_id] = val
                    continue

                # MATH LOGIC (two inputs A + B, optional third C for 3-way average)
                if isinstance(n, ImageMathNode):
                    src_a = logic_map.get(n.input_a_id)
                    src_b = logic_map.get(n.input_b_id)
                    src_c = logic_map.get(n.input_c_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    val_c = stream.get(src_c)
                    # Run if at least one input exists
                    if val_a is not None or val_b is not None:
                        stream[n.output_id] = n.process(val_a, val_b, val_c)
                        nodes_processed += 1

                # COLOR APPLY LOGIC (two inputs: mask + color)
                elif isinstance(n, ColorApplyNode):
                    src_mask  = logic_map.get(n.mask_id)
                    src_color = logic_map.get(n.color_id)
                    val_mask  = stream.get(src_mask)
                    val_color = stream.get(src_color)
                    # Wait until every *connected* pin has data before firing,
                    # otherwise the node fires early (pass 1) with one None input
                    # and then gets skipped on later passes when the second arrives.
                    mask_ready  = (src_mask  is None) or (val_mask  is not None)
                    color_ready = (src_color is None) or (val_color is not None)
                    if mask_ready and color_ready and (val_mask is not None or val_color is not None):
                        stream[n.output_id] = n.process(val_mask, val_color)
                        nodes_processed += 1

                # MASK REMAP LOGIC (two inputs: A=mask gate, B=color source)
                elif isinstance(n, MaskRemapNode):
                    src_a = logic_map.get(n.input_a_id)
                    src_b = logic_map.get(n.input_b_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    # Wait until every *connected* pin has data before firing
                    a_ready = (src_a is None) or (val_a is not None)
                    b_ready = (src_b is None) or (val_b is not None)
                    if a_ready and b_ready and (val_a is not None or val_b is not None):
                        stream[n.output_id] = n.process(val_a, val_b)
                        nodes_processed += 1

                # GUIDED FILTER LOGIC (two inputs: mask + guide)
                elif isinstance(n, GuidedFilterNode):
                    src_mask  = logic_map.get(n.mask_id)
                    src_guide = logic_map.get(n.guide_id)
                    val_mask  = stream.get(src_mask)
                    val_guide = stream.get(src_guide)
                    mask_ready  = (src_mask  is None) or (val_mask  is not None)
                    guide_ready = (src_guide is None) or (val_guide is not None)
                    if mask_ready and guide_ready and val_mask is not None:
                        stream[n.output_id] = n.process(val_mask, val_guide)
                        nodes_processed += 1

                # SNAPSHOT LOGIC (two inputs: before + after)
                elif isinstance(n, SnapshotContactSheetNode):
                    src_before = logic_map.get(n.input_before_id)
                    src_after  = logic_map.get(n.input_after_id)
                    val_before = stream.get(src_before)
                    val_after  = stream.get(src_after)
                    # Run if the After image is available
                    if val_after is not None:
                        stream[n.output_id] = n.process(val_before, val_after)
                        nodes_processed += 1

                else:
                    # Standard single-input logic
                    src_id = logic_map.get(n.input_id)
                    val = stream.get(src_id)
                    if val is not None:
                        if n.is_bypassed():
                            stream[n.output_id] = val   # pass through unchanged
                        elif not BaseNode._advancing and isinstance(n, (EdgeMagAccumulatorNode, DecayAccumulatorNode, MaxAccumulatorNode, BrightnessAccumulatorNode, MaskStackNode, EdgeScrollNode, SequentialStitchNode, ColorMaxAccumulatorNode, ColorDecayNode, GroupedBlendNode, TemporalVarianceNode, TemporalColorMapNode, OpticalFlowNode)) and hasattr(n, '_last_output') and n._last_output is not None:
                            stream[n.output_id] = n._last_output   # return cached result, don't accumulate
                        else:
                            result = n.process(val)
                            if isinstance(n, (EdgeMagAccumulatorNode, DecayAccumulatorNode, MaxAccumulatorNode, BrightnessAccumulatorNode, MaskStackNode, EdgeScrollNode, SequentialStitchNode, ColorMaxAccumulatorNode, ColorDecayNode, GroupedBlendNode, TemporalVarianceNode, TemporalColorMapNode, OpticalFlowNode)):
                                n._last_output = result
                            stream[n.output_id] = result
                        nodes_processed += 1
        
        if not global_processing_enabled: break
        if nodes_processed == 0: break

    # 3. GEOMETRY
    for n in nodes:
        if isinstance(n, ImageToPointCloudNode):
            if not global_processing_enabled: continue
            src       = logic_map.get(n.input_id)
            src_color = logic_map.get(n.color_id)
            src_alpha = logic_map.get(n.alpha_id)
            val       = stream.get(src)
            val_color = stream.get(src_color)
            val_alpha = stream.get(src_alpha)
            if val is not None:
                stream[n.output_id] = n.process(val, val_color, val_alpha)

    # 4. OUTPUTS
    for n in nodes:
        if isinstance(n, StudioHubNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            n.update_image(val, frame_index=force_frame_index)
        if isinstance(n, ImageViewerNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            n.update_image(val)
        if isinstance(n, PlyWriterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None: n.process(val, frame_index=force_frame_index)
        if isinstance(n, ImageExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
            elif force_frame_index == 0:
                print(f"ImageExporter '{dpg.get_value(n.name_id)}': no data — is it connected?")
        if isinstance(n, CSVExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None: n.process(val, frame_index=force_frame_index)
        if isinstance(n, NormalPlyExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None: n.process(val, frame_index=force_frame_index)
        if isinstance(n, ContourMeshExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None: n.process(val, frame_index=force_frame_index)

def spawn_node(node_class, title, _pos=None):
    force_pause()
    # Spawn near the centre of the current viewport so nodes don't pile up
    # at the top-left corner regardless of where the user has scrolled/panned.
    vw = dpg.get_viewport_width()
    vh = dpg.get_viewport_height()
    center = [max(50, vw // 2 - 120), max(50, vh // 2 - 80)]
    n = node_class(title, center)
    nodes.append(n)
    smart_refresh()
    return n

def add_gen(s,d): spawn_node(PatternGenNode, "Pattern Gen", [50, 50])
def add_video(s,d): 
    n = spawn_node(VideoLoaderNode, "Video Loader", [50, 200])
    dpg.set_item_callback(n.scrub_id, lambda: smart_refresh()); dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
def add_seq(s,d):
    n = spawn_node(ImageSequenceNode, "Img Sequence", [50, 350])
    dpg.set_item_callback(n.scrub_id, lambda: smart_refresh())
    dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
    n._node_getter = lambda: nodes

def add_morph(s,d): 
    n = spawn_node(MorphNode, "Vision Tool", [250, 50])
    dpg.set_item_callback(n.mode_id, lambda: smart_refresh()); dpg.set_item_callback(n.iter_id, lambda: smart_refresh())
def add_auto(s,d):
    n = spawn_node(AutoThresholdNode, "Threshold Cut", [250, 150])
    dpg.set_item_callback(n.bias_id, lambda: smart_refresh())
def add_time(s,d): 
    n = spawn_node(TimeFeedbackNode, "Time Ghost", [250, 250])
    dpg.set_item_callback(n.factor_id, lambda: smart_refresh()); dpg.set_item_callback(n.reset_id, lambda: smart_refresh()); dpg.set_item_callback(n.freeze_id, lambda: smart_refresh())
def add_edge(s,d): 
    n = spawn_node(EdgeFinderNode, "Edge Engine", [250, 350])
    dpg.set_item_callback(n.mode_id, lambda: smart_refresh()); dpg.set_item_callback(n.param1_id, lambda: smart_refresh()); dpg.set_item_callback(n.param2_id, lambda: smart_refresh())
def add_math(s,d): 
    # RESTORED SPAWNER
    n = spawn_node(ImageMathNode, "Hybrid Logic", [450, 250])
    dpg.set_item_callback(n.op_id, lambda: smart_refresh())
def add_mask_remap(s,d):
    n = spawn_node(MaskRemapNode, "Mask Remap", [250, 150])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())
def add_color_max_accum(s,d):
    n = spawn_node(ColorMaxAccumulatorNode, "Color Max Accum", [250, 150])
    dpg.set_item_callback(n.add_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.sub_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())
    dpg.set_item_callback(n.reset_id, lambda: smart_refresh())
def add_color_decay(s,d):
    n = spawn_node(ColorDecayNode, "Color Decay", [250, 150])
    dpg.set_item_callback(n.decay_id, lambda: smart_refresh())
    dpg.set_item_callback(n.reset_id, lambda: smart_refresh())
def add_color_apply(s,d):
    n = spawn_node(ColorApplyNode, "Color Apply", [250, 150])
    dpg.set_item_callback(n.mode_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
def add_invert(s,d):
    n = spawn_node(InvertNode, "Invert", [250, 150])
def add_levels(s,d):
    n = spawn_node(LevelsNode, "Levels", [250, 150])
    dpg.set_item_callback(n.black_id, lambda: smart_refresh())
    dpg.set_item_callback(n.white_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())
def add_downsample(s,d): spawn_node(DownsampleNode, "Downsample", [250, 50])
def add_upscale(s,d): spawn_node(UpscaleNode, "Upscale", [650, 150])
def add_outer_shell(s,d): spawn_node(OuterShellNode, "Outer Shell", [450, 150])
def add_contour_sample(s,d): spawn_node(ContourSampleNode, "Contour Sampler", [650, 150])
def add_frame_cap(s,d): spawn_node(FrameCapNode, "Frame Cap", [650, 250])
def add_shape_fill(s,d): spawn_node(ShapeFillNode, "Shape Fill", [450, 250])
def add_ping_pong(s,d): spawn_node(PingPongNode, "Ping-Pong Fill", [450, 350])

def add_bilateral(s,d):
    n = spawn_node(BilateralFilterNode, "Bilateral Filter", [250, 150])
    dpg.set_item_callback(n.diam_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.sig_col_id, lambda: smart_refresh())
    dpg.set_item_callback(n.sig_spc_id, lambda: smart_refresh())
def add_crop(s,d):
    n = spawn_node(CropNode, "Crop Tool", [250, 50])
    dpg.set_item_callback(n.x_id, lambda: smart_refresh()); dpg.set_item_callback(n.y_id, lambda: smart_refresh()); dpg.set_item_callback(n.w_id, lambda: smart_refresh()); dpg.set_item_callback(n.h_id, lambda: smart_refresh())

def add_snapshot(s,d): spawn_node(SnapshotContactSheetNode, "Contact Sheet", [650, 300])

def add_color_mask(s,d):
    n = spawn_node(ColorMaskNode, "Color Mask", [450, 350])
    dpg.set_item_callback(n.threshold_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())

def add_max_accum(s,d):
    n = spawn_node(MaxAccumulatorNode, "Max Accumulator", [450, 50])
    dpg.set_item_callback(n.add_id, lambda: smart_refresh())
    dpg.set_item_callback(n.sub_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())

def add_frame_filter(s,d):
    n = spawn_node(FrameFilterNode, "Frame Filter", [250, 450])
    dpg.set_item_callback(n.pct_id, lambda: smart_refresh())
    dpg.set_item_callback(n.px_thresh_id, lambda: smart_refresh())

def add_brightness_accum(s,d):
    n = spawn_node(BrightnessAccumulatorNode, "Brightness Stacker", [450, 150])
    dpg.set_item_callback(n.total_id, lambda: smart_refresh())
    dpg.set_item_callback(n.pf_id, lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.dampen_id, lambda: smart_refresh())

def add_seq_stitch(s,d):
    n = spawn_node(SequentialStitchNode, "Sequential Stitch", [450, 250])
    dpg.set_item_callback(n.sample_y_id, lambda: smart_refresh())
    dpg.set_item_callback(n.section_id, lambda: smart_refresh())
    dpg.set_item_callback(n.overlap_id, lambda: smart_refresh())
    dpg.set_item_callback(n.canvas_h_id, lambda: smart_refresh())

def add_csv_export(s,d): spawn_node(CSVExporterNode, "CSV Exporter", [850, 350])

def add_grouped_blend(s,d):
    n = spawn_node(GroupedBlendNode, "Rolling Average", [450, 450])
    dpg.set_item_callback(n.group_id, lambda: smart_refresh())

def add_edge_scroll(s,d):
    n = spawn_node(EdgeScrollNode, "Edge Scroll", [450, 550])
    dpg.set_item_callback(n.mode_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.edge_str_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.nonedge_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.decay_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.max_scroll_id, lambda: smart_refresh())

def add_mask_stack(s,d):
    n = spawn_node(MaskStackNode, "Mask Stack", [450, 650])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.add_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.sub_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.radius_id, lambda: smart_refresh())

def add_random_tile(s,d):
    n = spawn_node(RandomTileBlendNode, "Random Tile Blend", [450, 750])
    dpg.set_item_callback(n.mean_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.std_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.aspect_id, lambda: smart_refresh())

def add_decay_accum(s,d):
    n = spawn_node(DecayAccumulatorNode, "Decay Accumulator", [450, 150])
    dpg.set_item_callback(n.decay_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.direction_id, lambda: smart_refresh())

def add_edge_accum(s,d):
    n = spawn_node(EdgeMagAccumulatorNode, "Edge Accumulator", [450, 50])
    dpg.set_item_callback(n.threshold_id, lambda: smart_refresh())
    dpg.set_item_callback(n.edge_scale_id, lambda: smart_refresh())
    dpg.set_item_callback(n.add_factor_id, lambda: smart_refresh())
    dpg.set_item_callback(n.sub_factor_id, lambda: smart_refresh())

def add_blob_detector(s,d):
    n = spawn_node(BlobDetectorNode, "Blob Detector", [250, 50])
    dpg.set_item_callback(n.min_r_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.max_r_id,  lambda: smart_refresh())
def add_contour_blob(s,d):
    n = spawn_node(ContourBlobNode, "Contour Blob Tracker", [250, 50])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.min_a_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.max_a_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())

def add_distance_field(s,d):
    n = spawn_node(DistanceFieldNode, "Distance Field", [250, 200])
    dpg.set_item_callback(n.thresh_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.norm_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,  lambda: smart_refresh())

def add_optical_flow(s,d):
    n = spawn_node(OpticalFlowNode, "Optical Flow", [450, 50])
    dpg.set_item_callback(n.mode_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.scale_id, lambda: smart_refresh())

def add_temporal_variance(s,d):
    n = spawn_node(TemporalVarianceNode, "Temporal Variance", [450, 200])
    dpg.set_item_callback(n.buf_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.boost_id, lambda: smart_refresh())

def add_temporal_color_map(s,d):
    n = spawn_node(TemporalColorMapNode, "Temporal Color Map", [450, 350])
    dpg.set_item_callback(n.buf_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id, lambda: smart_refresh())

def add_guided_filter(s,d): spawn_node(GuidedFilterNode, "Guided Filter", [450, 200])

def add_param_anim(s,d):
    n = spawn_node(ParamAnimNode, "Param Animator", [450, 200])
    n._session_getter = lambda: (nodes, active_links)

def add_image_export(s,d):
    n = spawn_node(ImageExporterNode, "Image Exporter", [850, 50])
    # Give the node access to live session data so Save Checkpoint
    # can write a workspace.json alongside the image.
    n._session_getter = lambda: (nodes, active_links)

def add_hub(s,d):
    n = spawn_node(StudioHubNode, "Studio Hub", [900, 50])
    n._session_getter = lambda: (nodes, active_links)
    dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))

def add_view(s,d): spawn_node(ImageViewerNode, "Viewer", [650, 50])
def add_geo(s,d): 
    n = spawn_node(ImageToPointCloudNode, "Pixel -> Point", [650, 200])
    dpg.set_item_callback(n.height_id, lambda: smart_refresh())
def add_writer(s,d): spawn_node(PlyWriterNode, "PLY Exporter", [850, 200])
def add_normal_ply(s,d): spawn_node(NormalPlyExporterNode, "Normal PLY Exporter", [850, 250])
def add_contour_mesh(s,d): spawn_node(ContourMeshExporterNode, "Contour Mesh Exporter", [850, 300])

dpg.create_viewport(title='Sculpture Logic Studio', width=1200, height=800)
dpg.setup_dearpygui()

with dpg.window(label="Digital Workbench", width=1200, height=800):
    with dpg.menu_bar():
        dpg.add_menu_item(label="[ Reset Frame ]",    callback=reset_all_frames)
        dpg.add_menu_item(label="[ Reset All ]",      callback=reset_all_accumulators)
        dpg.add_menu_item(label="[ Refresh ]",        callback=force_refresh_once)
        dpg.add_menu_item(label="[ ? Controls ]",     callback=show_controls)
        with dpg.menu(label="Edit"):
            dpg.add_menu_item(label="Duplicate Selected  (Cmd+D)", callback=trigger_duplicate)
        with dpg.menu(label="System"):
            dpg.add_menu_item(label="Enable Processing", check=True, default_value=True, callback=toggle_processing)
            dpg.add_menu_item(label="Force Refresh", callback=lambda: run_pipeline())
            dpg.add_separator()
            dpg.add_menu_item(label="Save Workspace (JSON)", callback=save_current_session)
            dpg.add_menu_item(label="Load Workspace (JSON)", callback=load_current_session)
            dpg.add_menu_item(label="Load Workspace from File...", callback=load_session_from_file)
            
        with dpg.menu(label="Inputs"):
            dpg.add_menu_item(label="Pattern Gen", callback=add_gen)
            dpg.add_menu_item(label="Video File", callback=add_video)
            dpg.add_menu_item(label="Image Sequence", callback=add_seq)
        with dpg.menu(label="Vision"):
            dpg.add_menu_item(label="Crop Tool", callback=add_crop)
            dpg.add_menu_item(label="Edge Engine", callback=add_edge)
            dpg.add_menu_item(label="Hybrid Logic (Math)", callback=add_math)
            dpg.add_menu_item(label="Morphology", callback=add_morph)
            dpg.add_menu_item(label="Threshold Cut", callback=add_auto)
            dpg.add_menu_item(label="Invert", callback=add_invert)
            dpg.add_menu_item(label="Levels", callback=add_levels)
            dpg.add_menu_item(label="Bilateral Filter", callback=add_bilateral)
            dpg.add_menu_item(label="Downsample", callback=add_downsample)
            dpg.add_menu_item(label="Upscale (Lanczos)", callback=add_upscale)
            dpg.add_menu_item(label="Outer Shell", callback=add_outer_shell)
            dpg.add_menu_item(label="Contour Sampler", callback=add_contour_sample)
            dpg.add_menu_item(label="Frame Cap", callback=add_frame_cap)
            dpg.add_menu_item(label="Shape Fill", callback=add_shape_fill)
            dpg.add_menu_item(label="Ping-Pong Fill", callback=add_ping_pong)
            dpg.add_menu_item(label="Time Ghost", callback=add_time)
            dpg.add_menu_item(label="Blob Detector", callback=add_blob_detector)
            dpg.add_menu_item(label="Contour Blob Tracker", callback=add_contour_blob)
            dpg.add_menu_item(label="Distance Field", callback=add_distance_field)
        with dpg.menu(label="Compositing"):
            dpg.add_menu_item(label="Mask Remap", callback=add_mask_remap)
            dpg.add_menu_item(label="Color Apply", callback=add_color_apply)
            dpg.add_menu_item(label="Color Max Accumulator", callback=add_color_max_accum)
            dpg.add_menu_item(label="Color Decay", callback=add_color_decay)
            dpg.add_menu_item(label="Color Mask", callback=add_color_mask)
            dpg.add_menu_item(label="Decay Accumulator", callback=add_decay_accum)
            dpg.add_menu_item(label="Edge Mag Accumulator", callback=add_edge_accum)
            dpg.add_menu_item(label="Max Brightness Accumulator", callback=add_max_accum)
            dpg.add_menu_item(label="Brightness Stacker", callback=add_brightness_accum)
            dpg.add_menu_item(label="Sequential Stitch", callback=add_seq_stitch)
            dpg.add_menu_item(label="Frame Filter", callback=add_frame_filter)
            dpg.add_menu_item(label="Rolling Average", callback=add_grouped_blend)
            dpg.add_menu_item(label="Edge Scroll Composite", callback=add_edge_scroll)
            dpg.add_menu_item(label="Mask Stack", callback=add_mask_stack)
            dpg.add_menu_item(label="Random Tile Blend", callback=add_random_tile)
            dpg.add_menu_item(label="Contact Sheet Recorder", callback=add_snapshot)
            dpg.add_menu_item(label="Optical Flow", callback=add_optical_flow)
            dpg.add_menu_item(label="Temporal Variance", callback=add_temporal_variance)
            dpg.add_menu_item(label="Temporal Color Map", callback=add_temporal_color_map)
            dpg.add_menu_item(label="Guided Filter (Mask Refine)", callback=add_guided_filter)
            dpg.add_menu_item(label="Parameter Animator", callback=add_param_anim)
        with dpg.menu(label="Outputs"):
            dpg.add_menu_item(label="Studio Hub (viewer + save)", callback=add_hub)
            dpg.add_menu_item(label="Viewer", callback=add_view)
            dpg.add_menu_item(label="Image Exporter", callback=add_image_export)
            dpg.add_menu_item(label="CSV Point Exporter", callback=add_csv_export)
            dpg.add_menu_item(label="Pixel -> Point Cloud", callback=add_geo)
            dpg.add_menu_item(label="PLY Exporter", callback=add_writer)
            dpg.add_menu_item(label="Normal PLY Exporter", callback=add_normal_ply)
            dpg.add_menu_item(label="Contour Mesh Exporter", callback=add_contour_mesh)

    with dpg.node_editor(callback=link_cb, delink_callback=delink_cb, tag="main_editor", minimap=True):
        pass

with dpg.handler_registry():
    dpg.add_key_press_handler(key=dpg.mvKey_Delete, callback=trigger_delete)
    dpg.add_key_press_handler(key=dpg.mvKey_Back,   callback=trigger_delete)
    dpg.add_key_press_handler(key=dpg.mvKey_D,      callback=lambda s,a: trigger_duplicate() if dpg.is_key_down(dpg.mvKey_LWin) or dpg.is_key_down(dpg.mvKey_RWin) else None)

dpg.show_viewport()

target_fps = 30
frame_duration = 1.0 / target_fps
last_time = 0

while dpg.is_dearpygui_running():
    current_time = time.time()
    if current_time - last_time >= frame_duration:
        needs_update = False
        for n in nodes:
            if isinstance(n, VideoLoaderNode):
                if n.advance_frame(): needs_update = True
            if isinstance(n, ImageSequenceNode):
                if n.advance_frame(): needs_update = True
        if needs_update:
            BaseNode._advancing = True
            run_pipeline()
            BaseNode._advancing = False
            last_time = current_time
    dpg.render_dearpygui_frame()

dpg.destroy_context()