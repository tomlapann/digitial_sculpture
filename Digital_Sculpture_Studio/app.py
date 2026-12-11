import dearpygui.dearpygui as dpg
import time
import os
import sys
import subprocess
import threading

# Absolute path to workspace.json, always next to app.py regardless of
# which directory the app is launched from.
_APP_DIR       = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_PATH = os.path.join(_APP_DIR, "workspace.json")

# IMPORTS
from studio_libs.base import BaseNode
from studio_libs.inputs.generators import PatternGenNode
from studio_libs.inputs.media import VideoLoaderNode, ImageSequenceNode
from studio_libs.processors.vision import MorphNode, AutoThresholdNode, TimeFeedbackNode, EdgeFinderNode, CropNode, BlobDetectorNode, ContourBlobNode, DistanceFieldNode, InvertNode, LevelsNode, BilateralFilterNode, DownsampleNode, UpscaleNode, OuterShellNode, ContourSampleNode, FrameCapNode, ShapeFillNode, PingPongNode, FrameRampNode, PhotoAdjustNode, RotateFlipNode, MaskBorderNode, FogRevealNode, MultiScaleRetinexNode, DetailSeparationNode, DifferenceOfGaussiansNode, AnisotropicDiffusionNode, SoftenArtifactsNode, EdgeGravityNode
from studio_libs.processors.geometry import ImageToPointCloudNode
# RESTORED MATH IMPORT
from studio_libs.processors.math import ImageMathNode
# COMPOSITING TOOLS
from studio_libs.processors.compositing import EdgeMagAccumulatorNode, SnapshotContactSheetNode, DecayAccumulatorNode, ColorMaskNode, MaxAccumulatorNode, FrameFilterNode, BrightnessAccumulatorNode, SequentialStitchNode, GroupedBlendNode, EdgeScrollNode, MaskStackNode, RandomTileBlendNode, OpticalFlowNode, TemporalVarianceNode, TemporalColorMapNode, ColorApplyNode, TintNode, ColorMaxAccumulatorNode, ColorDecayNode, MaskRemapNode, GuidedFilterNode, SelectiveFocusNode, ParamAnimNode, SlitScanNode, FrameDiffNode, PixelSortNode, GlowNode, ColorBandingNode, HueBandNode, CLAHENode, WatershedNode, KMeansQuantizeNode, FFTSpectrumNode, ToneBandNode, CellularAutomatonNode, ReactionDiffusionNode, ABCompareNode, RegionApplyNode, ColorReplaceNode, ColorAnalysisNode, ColorBleedNode, MaskLogicNode
from studio_libs.outputs.viewers import ImageViewerNode, StudioHubNode
from studio_libs.outputs.writers import PlyWriterNode, ImageExporterNode, CSVExporterNode, NormalPlyExporterNode, ContourMeshExporterNode, RollingWindowExporterNode
from studio_libs.outputs.pen_path import PenPathNode
from studio_libs.processors.classic import EdgeFinderClassicNode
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
        if isinstance(n, (VideoLoaderNode, ImageSequenceNode)):
            try:
                if dpg.get_value(n.play_id): return True
            except Exception:
                pass
    return False

def smart_refresh():
    if not is_video_playing():
        trigger_pipeline()

def force_refresh_once(sender=None, app_data=None):
    """Run one pipeline pass with _advancing=True so accumulators reprocess the current frame."""
    trigger_pipeline(advancing=True)

def reset_all_frames(sender=None, app_data=None):
    """Reset every loader back to frame 0."""
    for n in nodes:
        if hasattr(n, 'scrub_id'):
            try:
                dpg.set_value(n.scrub_id, 0)
            except Exception:
                pass
    smart_refresh()

def sync_and_play_sequences(sender=None, app_data=None):
    """Reset all image sequences to frame 0, sync their advance timers to the
    same timestamp, and start them all playing — so they stay frame-locked."""
    now = time.time()
    for n in nodes:
        if isinstance(n, ImageSequenceNode):
            try:
                dpg.set_value(n.scrub_id, 0)
                n._last_advance = now
                n._loops_done   = 0
                dpg.set_value(n.play_id, True)
            except Exception:
                pass
    trigger_pipeline()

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

def reset_and_play(sender=None, app_data=None):
    """Reset every accumulator AND rewind every loader to frame 0, then
    start playback — the one-click version of Reset All + scrub back to
    start + hit Play, for re-running an experiment from a clean slate."""
    now = time.time()
    for n in nodes:
        for method_name in ('reset', '_reset', 'reset_memory'):
            method = getattr(n, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass
                break
        n._last_output = None
        if hasattr(n, 'scrub_id'):
            try:
                dpg.set_value(n.scrub_id, 0)
            except Exception:
                pass
        if hasattr(n, '_loops_done'):
            n._loops_done = 0
        if hasattr(n, '_last_advance'):
            n._last_advance = now
        if hasattr(n, 'play_id'):
            try:
                dpg.set_value(n.play_id, True)
            except Exception:
                pass
    trigger_pipeline()

def toggle_processing(sender, app_data):
    global global_processing_enabled
    global_processing_enabled = app_data
    trigger_pipeline()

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
        "MaskBorderNode": MaskBorderNode,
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
        "FrameRampNode": FrameRampNode,
        "PhotoAdjustNode": PhotoAdjustNode,
        "RotateFlipNode": RotateFlipNode,
        "SlitScanNode": SlitScanNode,
        "FrameDiffNode": FrameDiffNode,
        "PixelSortNode": PixelSortNode,
        "GlowNode": GlowNode,
        "ColorBandingNode": ColorBandingNode,
        "HueBandNode": HueBandNode,
        "CLAHENode": CLAHENode,
        "WatershedNode": WatershedNode,
        "KMeansQuantizeNode": KMeansQuantizeNode,
        "FFTSpectrumNode": FFTSpectrumNode,
        "ToneBandNode": ToneBandNode,
        "CellularAutomatonNode": CellularAutomatonNode,
        "ReactionDiffusionNode": ReactionDiffusionNode,
        "ColorApplyNode": ColorApplyNode,
        "RegionApplyNode": RegionApplyNode,
        "TintNode": TintNode,
        "ColorMaxAccumulatorNode": ColorMaxAccumulatorNode,
        "ColorDecayNode": ColorDecayNode,
        "MaskRemapNode": MaskRemapNode,
        "GuidedFilterNode": GuidedFilterNode,
        "SelectiveFocusNode": SelectiveFocusNode,
        "ABCompareNode": ABCompareNode,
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
        "RollingWindowExporterNode": RollingWindowExporterNode,
        "PenPathNode": PenPathNode,
        "EdgeFinderClassicNode": EdgeFinderClassicNode,
        "ColorReplaceNode": ColorReplaceNode,
        "ColorAnalysisNode": ColorAnalysisNode,
        "ColorBleedNode":    ColorBleedNode,
        "FogRevealNode": FogRevealNode,
        "MultiScaleRetinexNode": MultiScaleRetinexNode,
        "DetailSeparationNode": DetailSeparationNode,
        "DifferenceOfGaussiansNode": DifferenceOfGaussiansNode,
        "AnisotropicDiffusionNode": AnisotropicDiffusionNode,
        "SoftenArtifactsNode": SoftenArtifactsNode,
        "EdgeGravityNode": EdgeGravityNode,
        "MaskLogicNode": MaskLogicNode,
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
        if isinstance(n, VideoLoaderNode):
            dpg.set_item_callback(n.scrub_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.play_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.loop_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
        if isinstance(n, ImageSequenceNode):
            dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
            n._node_getter = lambda: nodes
        if isinstance(n, RotateFlipNode):
            n._on_mode_change()
            def _make_rot_cb(node):
                def _cb():
                    node._on_mode_change()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.mode_id,   _make_rot_cb(n))
            dpg.set_item_callback(n.angle_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.expand_id, lambda: smart_refresh())
        if isinstance(n, WatershedNode):
            n._on_auto_change()
            def _make_ws_auto_cb(node):
                def _cb():
                    node._on_auto_change()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.auto_id,    _make_ws_auto_cb(n))
            dpg.set_item_callback(n.thresh_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.sure_fg_id, lambda: smart_refresh())
            dpg.set_item_callback(n.dilate_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.mode_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.seed_id,    lambda: smart_refresh())
        if isinstance(n, FFTSpectrumNode):
            n._on_mode_change()
            def _make_fft_mode_cb(node):
                def _cb():
                    node._on_mode_change()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.mode_id,      _make_fft_mode_cb(n))
            dpg.set_item_callback(n.radius_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.outer_rad_id, lambda: smart_refresh())
            dpg.set_item_callback(n.log_id,       lambda: smart_refresh())
        if isinstance(n, EdgeFinderClassicNode):
            # April-2026 Edge Engine: four controls, each just re-runs the pipeline
            for _id in (n.mode_id, n.param1_id, n.param2_id, n.blur_passes_id):
                dpg.set_item_callback(_id, lambda: smart_refresh())
        elif isinstance(n, EdgeFinderNode):
            n._on_mode_change()
            def _make_edge_mode_cb(node):
                def _cb():
                    node._on_mode_change()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.mode_id,           _make_edge_mode_cb(n))
            dpg.set_item_callback(n.blur_passes_id,    lambda: smart_refresh())
            def _make_canny_auto_cb(node):
                def _cb(sender, app_data):
                    node._on_auto_toggle(sender, app_data)
                    smart_refresh()
                return _cb
            def _make_canny_pct_cb(node):
                def _cb(sender, app_data):
                    node._on_pct_toggle(sender, app_data)
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.canny_auto_id,        _make_canny_auto_cb(n))
            dpg.set_item_callback(n.canny_pct_mode_id,    _make_canny_pct_cb(n))
            dpg.set_item_callback(n.canny_sensitivity_id, lambda: smart_refresh())
            dpg.set_item_callback(n.canny_low_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.canny_high_id,        lambda: smart_refresh())
            dpg.set_item_callback(n.canny_low_pct_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.canny_high_pct_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.canny_aperture_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.canny_gap_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.kernel_size_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.morph_radius_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.morph_iters_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.vote_floor_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.vote_center_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.median_k_id,       lambda: smart_refresh())
        if isinstance(n, CellularAutomatonNode):
            def _make_ca_preset_cb(node):
                def _cb():
                    node._apply_preset()
                    smart_refresh()
                return _cb
            def _make_ca_reset_cb(node):
                def _cb():
                    node._reset_state()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.preset_id,    _make_ca_preset_cb(n))
            dpg.set_item_callback(n.birth_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.survive_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.init_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.thresh_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.cell_size_id, lambda: smart_refresh())
            dpg.set_item_callback(n.influence_id, lambda: smart_refresh())
            dpg.set_item_callback(n.iters_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.decay_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.wrap_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.out_mode_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.reset_btn_id, _make_ca_reset_cb(n))
        if isinstance(n, ReactionDiffusionNode):
            def _make_rd_preset_cb(node):
                def _cb():
                    node._apply_preset()
                    smart_refresh()
                return _cb
            def _make_rd_reset_cb(node):
                def _cb():
                    node._reset_state()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.preset_id,    _make_rd_preset_cb(n))
            dpg.set_item_callback(n.f_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.k_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.du_id,        lambda: smart_refresh())
            dpg.set_item_callback(n.dv_id,        lambda: smart_refresh())
            dpg.set_item_callback(n.steps_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.scale_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.seed_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.out_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.reset_btn_id, _make_rd_reset_cb(n))
        if isinstance(n, ABCompareNode):
            n._on_mode_change()
        if isinstance(n, ColorMaskNode):
            dpg.set_item_callback(n.color_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.space_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.hue_range_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.brt_range_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.threshold_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.falloff_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.bell_width_id, lambda: smart_refresh())
            dpg.set_item_callback(n.invert_id,     lambda: smart_refresh())
        if isinstance(n, ColorReplaceNode):
            dpg.set_item_callback(n.src_color_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.tgt_color_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.tolerance_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.strength_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.mode_id,       lambda: smart_refresh())
        if isinstance(n, ColorAnalysisNode):
            dpg.set_item_callback(n.mode_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.invert_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.normalize_id, lambda: smart_refresh())
        if isinstance(n, ColorBleedNode):
            dpg.set_item_callback(n.bg_thresh_id, lambda: smart_refresh())
            dpg.set_item_callback(n.bg_color_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.bleed_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.falloff_id,   lambda: smart_refresh())
        if isinstance(n, MultiScaleRetinexNode):
            dpg.set_item_callback(n.sigma_fine_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.sigma_mid_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.sigma_coarse_id, lambda: smart_refresh())
            dpg.set_item_callback(n.gain_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.offset_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.norm_id,         lambda: smart_refresh())
        if isinstance(n, DetailSeparationNode):
            dpg.set_item_callback(n.radius_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.color_sig_id, lambda: smart_refresh())
            dpg.set_item_callback(n.boost_id,     lambda: smart_refresh())
        if isinstance(n, DifferenceOfGaussiansNode):
            dpg.set_item_callback(n.inner_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.outer_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.boost_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.mode_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.norm_id,   lambda: smart_refresh())
        if isinstance(n, AnisotropicDiffusionNode):
            dpg.set_item_callback(n.iters_id, lambda: smart_refresh())
            dpg.set_item_callback(n.kappa_id, lambda: smart_refresh())
            dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())
            dpg.set_item_callback(n.mode_id,  lambda: smart_refresh())
        if isinstance(n, SoftenArtifactsNode):
            dpg.set_item_callback(n.feather_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.thresh_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.dither_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.dither_type_id, lambda: smart_refresh())
        if isinstance(n, EdgeGravityNode):
            dpg.set_item_callback(n.strength_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.magnet_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.thresh_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.iters_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.deepen_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.fade_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.ramp_mode_id, lambda: smart_refresh())
        if isinstance(n, FogRevealNode):
            n._on_mode_change(None, dpg.get_value(n.mode_id))
            def _make_fog_mode_cb(node):
                def _cb(sender, app_data):
                    node._on_mode_change(sender, app_data)
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.mode_id,        _make_fog_mode_cb(n))
            dpg.set_item_callback(n.patch_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.fog_color_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.strength_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.trans_floor_id, lambda: smart_refresh())
            dpg.set_item_callback(n.boost_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.iters_id,       lambda: smart_refresh())
        if isinstance(n, DistanceFieldNode):
            n._on_mode_change(None, dpg.get_value(n.df_mode_id))
            def _make_df_mode_cb(node):
                def _cb(sender, app_data):
                    node._on_mode_change(sender, app_data)
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.df_mode_id,      _make_df_mode_cb(n))
            dpg.set_item_callback(n.thresh_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.maxdist_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.target_color_id, lambda: smart_refresh())
            dpg.set_item_callback(n.color_space_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.tolerance_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.norm_id,         lambda: smart_refresh())
            dpg.set_item_callback(n.invert_id,       lambda: smart_refresh())
        if isinstance(n, AutoThresholdNode):
            n._on_mode_change(None, dpg.get_value(n.mode_id))
            def _make_thresh_mode_cb(node):
                def _cb(sender, app_data):
                    node._on_mode_change(sender, app_data)
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.mode_id,   _make_thresh_mode_cb(n))
            dpg.set_item_callback(n.bias_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.cutoff_id, lambda: smart_refresh())
            dpg.set_item_callback(n.pct_id,    lambda: smart_refresh())
        if isinstance(n, TimeFeedbackNode):
            dpg.set_item_callback(n.mode_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.factor_id, lambda: smart_refresh())
            dpg.set_item_callback(n.freeze_id, lambda: smart_refresh())
            def _make_ghost_reset_cb(node):
                def _cb(s=None, a=None):
                    node.reset_memory()
                    smart_refresh()
                return _cb
            dpg.set_item_callback(n.reset_id, _make_ghost_reset_cb(n))
        if isinstance(n, PixelSortNode):
            dpg.set_item_callback(n.sel_mode_id,  n._on_sel_change)
            dpg.set_item_callback(n.thresh_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.key_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.axis_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.reverse_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.mode_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.max_span_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.chance_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.wrap_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.band_width_id,lambda: smart_refresh())
            dpg.set_item_callback(n.band_gap_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.density_id,   lambda: smart_refresh())
        if isinstance(n, SlitScanNode):
            dpg.set_item_callback(n.sample_x_id,    lambda: smart_refresh())
            dpg.set_item_callback(n.strip_w_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.sample_step_id, lambda: smart_refresh())
            dpg.set_item_callback(n.track_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.ping_pong_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.step_id,        lambda: smart_refresh())
            dpg.set_item_callback(n.window_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.blend_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.falloff_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.blend_mode_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.out_w_id,       lambda: smart_refresh())
            dpg.set_item_callback(n.dir_id,         lambda: smart_refresh())
        if isinstance(n, GuidedFilterNode):
            dpg.set_item_callback(n.expand_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.radius_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.eps_id,      lambda: smart_refresh())
            dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
            dpg.set_item_callback(n.thresh_id,   lambda: smart_refresh())
            dpg.set_item_callback(n.binary_id,   lambda: smart_refresh())
        if isinstance(n, SelectiveFocusNode):
            dpg.set_item_callback(n.sharpen_id,  lambda: smart_refresh())
            dpg.set_item_callback(n.blur_id,     lambda: smart_refresh())
            dpg.set_item_callback(n.softness_id, lambda: smart_refresh())
            dpg.set_item_callback(n.invert_id,   lambda: smart_refresh())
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

    # Reset any accumulator that has its "Reset on Batch" checkbox ticked
    _batch_log_lines = []
    for n in nodes:
        wants_reset = n.should_reset_on_batch()
        if wants_reset:
            reset_called = False
            for method_name in ('reset', '_reset', 'reset_memory'):
                method = getattr(n, method_name, None)
                if callable(method):
                    try:
                        method()
                        reset_called = True
                        _batch_log_lines.append(f"RESET  {n.__class__.__name__} → {method_name}()")
                    except Exception as _e:
                        _batch_log_lines.append(f"FAILED {n.__class__.__name__} → {method_name}(): {_e}")
                    break
            if not reset_called:
                _batch_log_lines.append(f"WARN   {n.__class__.__name__} → no reset method found")
            n._last_output = None

    # Show a popup in the app so results are visible without a terminal
    def _show_reset_popup():
        _win = dpg.generate_uuid()
        if _batch_log_lines:
            body = "\n".join(_batch_log_lines)
        else:
            body = "(No nodes had Reset on Batch checked)"
        with dpg.window(label="Batch — Reset Report", modal=True, tag=_win,
                        width=480, height=300, no_scrollbar=False):
            dpg.add_text(body, wrap=460)
            dpg.add_separator()
            dpg.add_button(label="OK  (batch will still run)",
                           callback=lambda: dpg.delete_item(_win))
    _show_reset_popup()

    global global_processing_enabled, _batch_running
    was_enabled = global_processing_enabled
    global_processing_enabled = True

    # Drain any in-flight background pipeline thread before we take over.
    # Without this, the background thread and the synchronous batch loop
    # both write into the same accumulator buffers → corrupted export frames.
    if _pipeline_thread is not None and _pipeline_thread.is_alive():
        _pipeline_thread.join(timeout=5.0)

    _batch_running = True   # block trigger_pipeline() for the duration
    frame_list = list(range(start, end + 1, step))
    total = len(frame_list)
    print(f"--- BATCHING {start} -> {end} ({total} frames) ---")
    BaseNode._advancing = True
    try:
        for i, frame_idx in enumerate(frame_list):
            if has_status:
                dpg.set_value(batch_node.batch_status_id, f"Frame {i+1}/{total}...")
            run_pipeline(force_frame_index=frame_idx)
    finally:
        BaseNode._advancing = False
        _batch_running = False
        global_processing_enabled = was_enabled

    # Auto-flush any PLY writers in Accumulate mode
    for n in nodes:
        if isinstance(n, PlyWriterNode) and dpg.get_value(n.accum_id) and dpg.get_value(n.auto_id):
            n._flush_accumulated()

    # Auto-flush contour mesh exporters
    for n in nodes:
        if isinstance(n, ContourMeshExporterNode) and dpg.get_value(n.batch_id):
            n._flush_mesh()

    # Pen Path nodes: plan the plot from the frames they collected
    for n in nodes:
        if isinstance(n, PenPathNode) and dpg.get_value(n.ui['autosave']):
            n.plan_and_save()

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

_pipeline_thread    = None
_pipeline_pending   = False
_pending_advancing  = False   # True if any skipped call wanted advancing=True
_batch_running      = False   # True while run_batch() owns the pipeline

def trigger_pipeline(advancing=False, force_frame_index=None):
    """Run the pipeline on a background thread so DPG stays responsive.
    If a run is already in progress, queue a re-run. If any queued call
    wanted advancing=True (a real frame advance), the re-run also uses
    advancing=True so accumulators don't miss the frame.
    Suppressed entirely while a synchronous batch is running to prevent
    the background thread from corrupting shared accumulator buffers."""
    global _pipeline_thread, _pipeline_pending, _pending_advancing
    if _batch_running:
        return  # batch owns the pipeline; background thread must not interfere
    if _pipeline_thread is not None and _pipeline_thread.is_alive():
        _pipeline_pending  = True
        # Once any skipped call is advancing, keep it advancing.
        _pending_advancing = _pending_advancing or advancing
        return
    _pipeline_pending  = False
    _pending_advancing = False
    def _bg():
        global _pipeline_thread
        try:
            BaseNode._advancing = advancing
            run_pipeline(force_frame_index)
        finally:
            BaseNode._advancing = False
    _pipeline_thread = threading.Thread(target=_bg, daemon=True)
    _pipeline_thread.start()

def _run_pipeline_inner(force_frame_index=None):
    # Defensive: wire session getter for any hub/exporter that lost it (e.g. after load)
    for n in nodes:
        if isinstance(n, (StudioHubNode, ImageExporterNode, PenPathNode)) and n._session_getter is None:
            n._session_getter = lambda: (nodes, active_links)

    # Track current frame so ramp/adjustment nodes can interpolate over time
    if force_frame_index is not None:
        BaseNode._current_frame = force_frame_index
    else:
        BaseNode._current_frame = 0
        for n in nodes:
            if isinstance(n, (ImageSequenceNode, VideoLoaderNode)):
                try:
                    BaseNode._current_frame = int(dpg.get_value(n.scrub_id))
                except Exception:
                    pass
                break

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
            if isinstance(n, MorphNode) or isinstance(n, AutoThresholdNode) or isinstance(n, TimeFeedbackNode) or isinstance(n, EdgeFinderNode) or isinstance(n, CropNode) or isinstance(n, ImageMathNode) or isinstance(n, EdgeMagAccumulatorNode) or isinstance(n, DecayAccumulatorNode) or isinstance(n, SnapshotContactSheetNode) or isinstance(n, ColorMaskNode) or isinstance(n, MaxAccumulatorNode) or isinstance(n, FrameFilterNode) or isinstance(n, BrightnessAccumulatorNode) or isinstance(n, SequentialStitchNode) or isinstance(n, GroupedBlendNode) or isinstance(n, EdgeScrollNode) or isinstance(n, MaskStackNode) or isinstance(n, RandomTileBlendNode) or isinstance(n, BlobDetectorNode) or isinstance(n, ContourBlobNode) or isinstance(n, DistanceFieldNode) or isinstance(n, OpticalFlowNode) or isinstance(n, TemporalVarianceNode) or isinstance(n, TemporalColorMapNode) or isinstance(n, InvertNode) or isinstance(n, LevelsNode) or isinstance(n, BilateralFilterNode) or isinstance(n, ColorApplyNode) or isinstance(n, TintNode) or isinstance(n, ColorMaxAccumulatorNode) or isinstance(n, ColorDecayNode) or isinstance(n, MaskRemapNode) or isinstance(n, GuidedFilterNode) or isinstance(n, SelectiveFocusNode) or isinstance(n, DownsampleNode) or isinstance(n, UpscaleNode) or isinstance(n, OuterShellNode) or isinstance(n, ContourSampleNode) or isinstance(n, FrameCapNode) or isinstance(n, ShapeFillNode) or isinstance(n, PingPongNode) or isinstance(n, ParamAnimNode) or isinstance(n, FrameRampNode) or isinstance(n, PhotoAdjustNode) or isinstance(n, RotateFlipNode) or isinstance(n, SlitScanNode) or isinstance(n, FrameDiffNode) or isinstance(n, PixelSortNode) or isinstance(n, GlowNode) or isinstance(n, ColorBandingNode) or isinstance(n, HueBandNode) or isinstance(n, CLAHENode) or isinstance(n, WatershedNode) or isinstance(n, KMeansQuantizeNode) or isinstance(n, FFTSpectrumNode) or isinstance(n, ToneBandNode) or isinstance(n, CellularAutomatonNode) or isinstance(n, ReactionDiffusionNode) or isinstance(n, ABCompareNode) or isinstance(n, MaskBorderNode) or isinstance(n, RegionApplyNode) or isinstance(n, ColorReplaceNode) or isinstance(n, FogRevealNode) or isinstance(n, MultiScaleRetinexNode) or isinstance(n, DetailSeparationNode) or isinstance(n, DifferenceOfGaussiansNode) or isinstance(n, AnisotropicDiffusionNode) or isinstance(n, SoftenArtifactsNode) or isinstance(n, ColorAnalysisNode) or isinstance(n, ColorBleedNode) or isinstance(n, EdgeGravityNode) or isinstance(n, MaskLogicNode) or isinstance(n, PenPathNode):
                
                if n.output_id in stream: continue
                
                if not global_processing_enabled:
                    if isinstance(n, (ImageMathNode, MaskRemapNode, MaskLogicNode)):
                        src = logic_map.get(n.input_a_id)
                        val = stream.get(src)
                        if val is not None: stream[n.output_id] = val
                    elif isinstance(n, ABCompareNode):
                        src = logic_map.get(n.image_a_id)
                        val = stream.get(src)
                        if val is not None: stream[n.output_id] = val
                    elif isinstance(n, (ColorApplyNode, SelectiveFocusNode, GuidedFilterNode, SnapshotContactSheetNode)):
                        pass  # multi-input nodes: skip pass-through when processing disabled
                    else:
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if val is not None: stream[n.output_id] = val
                    continue

                try:
                    # MATH LOGIC (two inputs A + B, optional third C for 3-way average)
                    if isinstance(n, ImageMathNode):
                        src_a = logic_map.get(n.input_a_id)
                        src_b = logic_map.get(n.input_b_id)
                        src_c = logic_map.get(n.input_c_id)
                        val_a = stream.get(src_a)
                        val_b = stream.get(src_b)
                        val_c = stream.get(src_c)
                        # Wait until every *connected* pin has data — same guard
                        # used by ColorApply/MaskRemap so the node doesn't fire
                        # early with one input missing and then get skipped.
                        a_ready = (src_a is None) or (val_a is not None)
                        b_ready = (src_b is None) or (val_b is not None)
                        c_ready = (src_c is None) or (val_c is not None)
                        if a_ready and b_ready and c_ready and (val_a is not None or val_b is not None):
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

                    # REGION APPLY LOGIC (three inputs: base + effect + mask)
                    elif isinstance(n, RegionApplyNode):
                        src_base   = logic_map.get(n.base_id)
                        src_effect = logic_map.get(n.effect_id)
                        src_mask   = logic_map.get(n.mask_id)
                        val_base   = stream.get(src_base)
                        val_effect = stream.get(src_effect)
                        val_mask   = stream.get(src_mask)
                        base_ready   = (src_base   is None) or (val_base   is not None)
                        effect_ready = (src_effect is None) or (val_effect is not None)
                        mask_ready   = (src_mask   is None) or (val_mask   is not None)
                        if base_ready and effect_ready and mask_ready and (val_base is not None or val_effect is not None):
                            stream[n.output_id] = n.process(val_base, val_effect, val_mask)
                            nodes_processed += 1

                    # FOG REVEAL (single image in, two outputs: revealed + fog density)
                    elif isinstance(n, FogRevealNode):
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if src is None or val is not None:
                            revealed, fog_density = n.process(val)
                            stream[n.output_id]     = revealed
                            stream[n.trans_out_id]  = fog_density
                            nodes_processed += 1

                    # MULTI-SCALE RETINEX (single in, two outputs: reflectance + illumination)
                    elif isinstance(n, MultiScaleRetinexNode):
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if src is None or val is not None:
                            reflectance, illumination = n.process(val)
                            stream[n.output_id]    = reflectance
                            stream[n.illum_out_id] = illumination
                            nodes_processed += 1

                    # DETAIL SEPARATION (single in, two outputs: detail + base)
                    elif isinstance(n, DetailSeparationNode):
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if src is None or val is not None:
                            detail, base = n.process(val)
                            stream[n.detail_id] = detail
                            stream[n.base_id]   = base
                            nodes_processed += 1

                    # EDGE GRAVITY (image + edge mask + optional draw zone → warped image)
                    elif isinstance(n, EdgeGravityNode):
                        src_img  = logic_map.get(n.img_id)
                        src_edge = logic_map.get(n.edge_id)
                        src_zone = logic_map.get(n.zone_id)
                        val_img  = stream.get(src_img)
                        val_edge = stream.get(src_edge)
                        val_zone = stream.get(src_zone)
                        img_ready  = (src_img  is None) or (val_img  is not None)
                        edge_ready = (src_edge is None) or (val_edge is not None)
                        zone_ready = (src_zone is None) or (val_zone is not None)
                        if img_ready and edge_ready and zone_ready and val_img is not None:
                            stream[n.output_id] = n.process(val_img, val_edge, val_zone)
                            nodes_processed += 1

                    # COLOR BLEED (image + optional paint mask + optional draw zone)
                    elif isinstance(n, ColorBleedNode):
                        src_img   = logic_map.get(n.input_id)
                        src_paint = logic_map.get(n.paint_mask_id)
                        src_zone  = logic_map.get(n.mask_id)
                        val_img   = stream.get(src_img)
                        val_paint = stream.get(src_paint)
                        val_zone  = stream.get(src_zone)
                        img_ready   = (src_img   is None) or (val_img   is not None)
                        paint_ready = (src_paint is None) or (val_paint is not None)
                        zone_ready  = (src_zone  is None) or (val_zone  is not None)
                        if img_ready and paint_ready and zone_ready and val_img is not None:
                            stream[n.output_id] = n.process(val_img, val_paint, val_zone)
                            nodes_processed += 1

                    # COLOR ANALYSIS (single in, two outputs: map + original pass-through)
                    elif isinstance(n, ColorAnalysisNode):
                        src = logic_map.get(n.input_id)
                        val = stream.get(src)
                        if src is None or val is not None:
                            stream[n.output_id]   = n.process(val)
                            stream[n.passthru_id] = val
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

                    # SELECTIVE FOCUS LOGIC (two inputs: image + mask)
                    elif isinstance(n, SelectiveFocusNode):
                        src_image = logic_map.get(n.image_id)
                        src_mask  = logic_map.get(n.mask_id)
                        val_image = stream.get(src_image)
                        val_mask  = stream.get(src_mask)
                        image_ready = (src_image is None) or (val_image is not None)
                        mask_ready  = (src_mask  is None) or (val_mask  is not None)
                        if image_ready and mask_ready and val_image is not None:
                            stream[n.output_id] = n.process(val_image, val_mask)
                            nodes_processed += 1

                    elif isinstance(n, ABCompareNode):
                        src_a = logic_map.get(n.image_a_id)
                        src_b = logic_map.get(n.image_b_id)
                        val_a = stream.get(src_a)
                        val_b = stream.get(src_b)
                        a_ready = (src_a is None) or (val_a is not None)
                        b_ready = (src_b is None) or (val_b is not None)
                        if a_ready and b_ready and (val_a is not None or val_b is not None):
                            stream[n.output_id] = n.process(val_a, val_b)
                            nodes_processed += 1

                    # MASK LOGIC (two inputs: A + optional B, boolean operations)
                    elif isinstance(n, MaskLogicNode):
                        src_a = logic_map.get(n.input_a_id)
                        src_b = logic_map.get(n.input_b_id)
                        val_a = stream.get(src_a)
                        val_b = stream.get(src_b)
                        a_ready = (src_a is None) or (val_a is not None)
                        b_ready = (src_b is None) or (val_b is not None)
                        if a_ready and b_ready and val_a is not None:
                            stream[n.output_id] = n.process(val_a, val_b)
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
                            elif not BaseNode._advancing and isinstance(n, (EdgeMagAccumulatorNode, DecayAccumulatorNode, MaxAccumulatorNode, BrightnessAccumulatorNode, MaskStackNode, EdgeScrollNode, SequentialStitchNode, ColorMaxAccumulatorNode, ColorDecayNode, GroupedBlendNode, TemporalVarianceNode, TemporalColorMapNode, OpticalFlowNode, SlitScanNode, FrameDiffNode)) and hasattr(n, '_last_output') and n._last_output is not None:
                                stream[n.output_id] = n._last_output   # return cached result, don't accumulate
                            else:
                                result = n.process(val)
                                if isinstance(n, (EdgeMagAccumulatorNode, DecayAccumulatorNode, MaxAccumulatorNode, BrightnessAccumulatorNode, MaskStackNode, EdgeScrollNode, SequentialStitchNode, ColorMaxAccumulatorNode, ColorDecayNode, GroupedBlendNode, TemporalVarianceNode, TemporalColorMapNode, OpticalFlowNode, SlitScanNode, FrameDiffNode)):
                                    n._last_output = result
                                stream[n.output_id] = result
                            nodes_processed += 1

                except Exception as _node_err:
                    print(f"[{n.__class__.__name__}] process() error: {_node_err}")
        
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
        if isinstance(n, RollingWindowExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None: n.process(val, frame_index=force_frame_index)

def _get_smart_spawn_pos():
    """Return a canvas position at the centre of the visible viewport.

    Strategy:
      Use one existing node as a reference point to compute the canvas
      pan offset (canvas_pos - node_screen_pos_relative_to_editor = pan).
      Then viewport centre in canvas space = pan + editor_size / 2.
      Falls back to centroid of all nodes if no state is available yet,
      or to a fixed default on an empty canvas.
    """
    try:
        e_min  = dpg.get_item_rect_min("main_editor")
        e_size = dpg.get_item_rect_size("main_editor")

        for n in nodes:
            try:
                canvas = dpg.get_item_pos(n.node_id)
                screen = dpg.get_item_state(n.node_id).get("rect_min")
                if canvas and screen:
                    # Pan offset: how many canvas units the view is shifted
                    pan_x = canvas[0] - (screen[0] - e_min[0])
                    pan_y = canvas[1] - (screen[1] - e_min[1])
                    cx = int(pan_x + e_size[0] / 2)
                    cy = int(pan_y + e_size[1] / 2)
                    # Offset slightly so the node doesn't land exactly on centre
                    return [cx - 100, cy - 60]
            except Exception:
                continue
    except Exception:
        pass

    # Fallback A — centroid of all nodes (pan not determinable yet)
    if nodes:
        positions = []
        for n in nodes:
            try:
                p = dpg.get_item_pos(n.node_id)
                if p:
                    positions.append(p)
            except Exception:
                pass
        if positions:
            cx = int(sum(p[0] for p in positions) / len(positions))
            cy = int(sum(p[1] for p in positions) / len(positions))
            return [cx + 50, cy + 50]

    # Fallback B — empty canvas
    return [100, 100]

def spawn_node(node_class, title, _pos=None):
    force_pause()
    pos = _get_smart_spawn_pos()
    n = node_class(title, pos)
    nodes.append(n)
    smart_refresh()
    return n

def add_gen(s,d): spawn_node(PatternGenNode, "Pattern Gen", [50, 50])
def add_video(s,d):
    n = spawn_node(VideoLoaderNode, "Video Loader", [50, 200])
    dpg.set_item_callback(n.scrub_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.play_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.loop_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.batch_btn_id, _make_batch_cb(n))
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
    def _thresh_mode_cb(sender, app_data):
        n._on_mode_change(sender, app_data)
        smart_refresh()
    dpg.set_item_callback(n.mode_id,   _thresh_mode_cb)
    dpg.set_item_callback(n.bias_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.cutoff_id, lambda: smart_refresh())
    dpg.set_item_callback(n.pct_id,    lambda: smart_refresh())
def add_time(s,d):
    n = spawn_node(TimeFeedbackNode, "Time Ghost", [250, 250])
    dpg.set_item_callback(n.mode_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.factor_id, lambda: smart_refresh())
    dpg.set_item_callback(n.reset_id,  lambda s=None, a=None: [n.reset_memory(), smart_refresh()])
    dpg.set_item_callback(n.freeze_id, lambda: smart_refresh())
def add_edge(s,d):
    n = spawn_node(EdgeFinderNode, "Edge Engine", [250, 350])
    def _edge_mode_cb():
        n._on_mode_change()
        smart_refresh()
    dpg.set_item_callback(n.mode_id,           _edge_mode_cb)
    dpg.set_item_callback(n.blur_passes_id,    lambda: smart_refresh())
    # Canny
    def _canny_auto_cb(sender, app_data):
        n._on_auto_toggle(sender, app_data)
        smart_refresh()
    def _canny_pct_cb(sender, app_data):
        n._on_pct_toggle(sender, app_data)
        smart_refresh()
    dpg.set_item_callback(n.canny_auto_id,        _canny_auto_cb)
    dpg.set_item_callback(n.canny_pct_mode_id,    _canny_pct_cb)
    dpg.set_item_callback(n.canny_sensitivity_id, lambda: smart_refresh())
    dpg.set_item_callback(n.canny_low_id,         lambda: smart_refresh())
    dpg.set_item_callback(n.canny_high_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.canny_low_pct_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.canny_high_pct_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.canny_aperture_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.canny_gap_id,         lambda: smart_refresh())
    # Kernel-based
    dpg.set_item_callback(n.kernel_size_id,    lambda: smart_refresh())
    # Morph Gradient
    dpg.set_item_callback(n.morph_radius_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.morph_iters_id,    lambda: smart_refresh())
    # Neighbor Vote
    dpg.set_item_callback(n.vote_floor_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.vote_center_id,    lambda: smart_refresh())
    # Median
    dpg.set_item_callback(n.median_k_id,       lambda: smart_refresh())
def add_math(s,d): 
    # RESTORED SPAWNER
    n = spawn_node(ImageMathNode, "Image Blend", [450, 250])
    dpg.set_item_callback(n.op_id, lambda: smart_refresh())
def add_mask_remap(s,d):
    n = spawn_node(MaskRemapNode, "Mask Remap", [250, 150])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())
def add_color_max_accum(s,d):
    n = spawn_node(ColorMaxAccumulatorNode, "Color Max Accum", [250, 150])
    dpg.set_item_callback(n.add_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.sub_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.reset_id,    lambda s=n: (s._reset(), smart_refresh()))
    dpg.set_item_callback(n.bg_color_id, lambda: smart_refresh())
def add_color_decay(s,d):
    n = spawn_node(ColorDecayNode, "Color Decay", [250, 150])
    dpg.set_item_callback(n.decay_id, lambda: smart_refresh())
    dpg.set_item_callback(n.reset_id, lambda: smart_refresh())
def add_color_apply(s,d):
    n = spawn_node(ColorApplyNode, "Color Apply", [250, 150])
    dpg.set_item_callback(n.mode_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
    dpg.set_item_callback(n.bg_color_id, lambda: smart_refresh())

def add_region_apply(s,d):
    n = spawn_node(RegionApplyNode, "Region Apply", [350, 150])
    dpg.set_item_callback(n.opacity_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.softness_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,   lambda: smart_refresh())
def add_tint(s,d):
    n = spawn_node(TintNode, "Tint", [250, 150])
    dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
def add_color_replace(s,d):
    n = spawn_node(ColorReplaceNode, "Color Replace", [450, 300])
    dpg.set_item_callback(n.src_color_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.tgt_color_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.tolerance_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,       lambda: smart_refresh())
def add_color_analysis(s,d):
    n = spawn_node(ColorAnalysisNode, "Color Analysis", [450, 300])
    dpg.set_item_callback(n.mode_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.normalize_id, lambda: smart_refresh())
def add_color_bleed(s,d):
    n = spawn_node(ColorBleedNode, "Color Bleed", [450, 300])
    dpg.set_item_callback(n.bg_thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.bg_color_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.bleed_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.falloff_id,   lambda: smart_refresh())
def add_invert(s,d):
    n = spawn_node(InvertNode, "Invert", [250, 150])
def add_levels(s,d):
    n = spawn_node(LevelsNode, "Levels", [250, 150])
    dpg.set_item_callback(n.black_id, lambda: smart_refresh())
    dpg.set_item_callback(n.white_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())
def add_downsample(s,d): spawn_node(DownsampleNode, "Downsample", [250, 50])
def add_upscale(s,d): spawn_node(UpscaleNode, "Upscale", [650, 150])
def add_outer_shell(s,d):
    n = spawn_node(OuterShellNode, "Outer Shell", [450, 150])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.close_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.open_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())
def add_contour_sample(s,d):
    n = spawn_node(ContourSampleNode, "Contour Sampler", [650, 150])
    dpg.set_item_callback(n.thresh_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.interval_id, lambda: smart_refresh())
    dpg.set_item_callback(n.minlen_id,   lambda: smart_refresh())
def add_frame_cap(s,d):
    n = spawn_node(FrameCapNode, "Frame Cap", [650, 250])
    dpg.set_item_callback(n.width_id, lambda: smart_refresh())
def add_shape_fill(s,d):
    n = spawn_node(ShapeFillNode, "Shape Fill", [450, 250])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gap_id,    lambda: smart_refresh())
def add_ping_pong(s,d):
    n = spawn_node(PingPongNode, "Ping-Pong Fill", [450, 350])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.close_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.open_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())
def add_frame_ramp(s,d):
    n = spawn_node(FrameRampNode, "Frame Ramp", [450, 250])
    dpg.set_item_callback(n.mode_id, lambda: smart_refresh())
    dpg.set_item_callback(n.sf_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.ef_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.sv_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.ev_id,   lambda: smart_refresh())
def add_photo_adjust(s,d):
    n = spawn_node(PhotoAdjustNode, "Photo Adjust", [450, 250])
    dpg.set_item_callback(n.exp_id, lambda: smart_refresh())
    dpg.set_item_callback(n.con_id, lambda: smart_refresh())
    dpg.set_item_callback(n.brt_id, lambda: smart_refresh())
    dpg.set_item_callback(n.sat_id, lambda: smart_refresh())
    dpg.set_item_callback(n.hue_id, lambda: smart_refresh())

def add_rotate_flip(s,d):
    n = spawn_node(RotateFlipNode, "Rotate / Flip", [250, 150])
    def _rot_mode_cb():
        n._on_mode_change()
        smart_refresh()
    dpg.set_item_callback(n.mode_id,   _rot_mode_cb)
    dpg.set_item_callback(n.angle_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.expand_id, lambda: smart_refresh())
def add_frame_diff(s,d):
    n = spawn_node(FrameDiffNode, "Frame Diff", [250, 150])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.amp_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,   lambda: smart_refresh())

def add_pixel_sort(s,d):
    n = spawn_node(PixelSortNode, "Pixel Sort", [250, 150])
    dpg.set_item_callback(n.thresh_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.key_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.axis_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.reverse_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.max_span_id, lambda: smart_refresh())
    dpg.set_item_callback(n.chance_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.wrap_id,     lambda: smart_refresh())

def add_tone_band(s,d):
    n = spawn_node(ToneBandNode, "Tone Band", [250, 150])
    dpg.set_item_callback(n.low_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.high_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.feather_id, lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,    lambda: smart_refresh())

def add_glow(s,d):
    n = spawn_node(GlowNode, "Glow", [250, 150])
    dpg.set_item_callback(n.thresh_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.radius_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
    dpg.set_item_callback(n.colorize_id, lambda: smart_refresh())
    dpg.set_item_callback(n.blend_id,    lambda: smart_refresh())

def add_color_banding(s,d):
    n = spawn_node(ColorBandingNode, "Color Banding", [250, 150])
    dpg.set_item_callback(n.mix_id, lambda: smart_refresh())
    for cid in n.c_ids:
        dpg.set_item_callback(cid, lambda: smart_refresh())

def add_hue_band(s,d):
    n = spawn_node(HueBandNode, "Hue Band", [250, 150])
    dpg.set_item_callback(n.hue_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.width_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.sat_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.feather_id, lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,    lambda: smart_refresh())

def add_clahe(s,d):
    n = spawn_node(CLAHENode, "CLAHE", [250, 150])
    dpg.set_item_callback(n.mode_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.clip_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.grid_id,  lambda: smart_refresh())

def add_watershed(s,d):
    n = spawn_node(WatershedNode, "Watershed", [250, 150])
    def _ws_auto_cb():
        n._on_auto_change()
        smart_refresh()
    dpg.set_item_callback(n.auto_id,    _ws_auto_cb)
    dpg.set_item_callback(n.thresh_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.sure_fg_id, lambda: smart_refresh())
    dpg.set_item_callback(n.dilate_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.seed_id,    lambda: smart_refresh())

def add_kmeans(s,d):
    n = spawn_node(KMeansQuantizeNode, "K-Means Quantize", [250, 150])
    dpg.set_item_callback(n.n_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.quality_id, lambda: smart_refresh())
    dpg.set_item_callback(n.palette_id, lambda: smart_refresh())

def add_fft(s,d):
    n = spawn_node(FFTSpectrumNode, "FFT Spectrum", [250, 150])
    def _fft_mode_cb():
        n._on_mode_change()
        smart_refresh()
    dpg.set_item_callback(n.mode_id,      _fft_mode_cb)
    dpg.set_item_callback(n.radius_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.outer_rad_id, lambda: smart_refresh())
    dpg.set_item_callback(n.log_id,       lambda: smart_refresh())

def add_cellular_automaton(s, d):
    n = spawn_node(CellularAutomatonNode, "Cellular Automaton", [250, 150])
    def _ca_preset_cb():
        n._apply_preset()
        smart_refresh()
    def _ca_reset_cb():
        n._reset_state()
        smart_refresh()
    dpg.set_item_callback(n.preset_id,    _ca_preset_cb)
    dpg.set_item_callback(n.birth_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.survive_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.init_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.cell_size_id, lambda: smart_refresh())
    dpg.set_item_callback(n.influence_id, lambda: smart_refresh())
    dpg.set_item_callback(n.iters_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.decay_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.wrap_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.out_mode_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.reset_btn_id, _ca_reset_cb)

def add_reaction_diffusion(s, d):
    n = spawn_node(ReactionDiffusionNode, "Reaction-Diffusion", [250, 150])
    def _rd_preset_cb():
        n._apply_preset()
        smart_refresh()
    def _rd_reset_cb():
        n._reset_state()
        smart_refresh()
    dpg.set_item_callback(n.preset_id,    _rd_preset_cb)
    dpg.set_item_callback(n.f_id,         lambda: smart_refresh())
    dpg.set_item_callback(n.k_id,         lambda: smart_refresh())
    dpg.set_item_callback(n.du_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.dv_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.steps_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.scale_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.seed_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.out_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.reset_btn_id, _rd_reset_cb)

def add_slit_scan(s,d):
    n = spawn_node(SlitScanNode, "Slit Scan", [450, 350])
    dpg.set_item_callback(n.sample_x_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.strip_w_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.sample_step_id, lambda: smart_refresh())
    dpg.set_item_callback(n.track_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.ping_pong_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.step_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.window_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.blend_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.blend_mode_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.falloff_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.out_w_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.dir_id,         lambda: smart_refresh())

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
    dpg.set_item_callback(n.color_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.space_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.hue_range_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.brt_range_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.threshold_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.falloff_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.bell_width_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,     lambda: smart_refresh())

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
    dpg.set_item_callback(n.mode_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.color_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.blur_id,        lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.below_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.edge_str_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.nonedge_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.decay_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.gradient_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.max_scroll_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.no_shift_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.step_toggle_id, lambda: smart_refresh())
    dpg.set_item_callback(n.step_size_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.step_dir_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.sample_x_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.section_w_id,   lambda: smart_refresh())

def add_mask_logic(s,d):
    n = spawn_node(MaskLogicNode, "Mask Logic", [450, 350])
    dpg.set_item_callback(n.mode_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.threshold_id, lambda: smart_refresh())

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

def add_fog_reveal(s,d):
    n = spawn_node(FogRevealNode, "Fog Reveal", [250, 200])
    def _fog_mode_cb(sender, app_data):
        n._on_mode_change(sender, app_data)
        smart_refresh()
    dpg.set_item_callback(n.mode_id,        _fog_mode_cb)
    dpg.set_item_callback(n.patch_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.fog_color_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.trans_floor_id, lambda: smart_refresh())
    dpg.set_item_callback(n.boost_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.iters_id,       lambda: smart_refresh())

def add_retinex(s,d):
    n = spawn_node(MultiScaleRetinexNode, "Multi-Scale Retinex", [250, 200])
    dpg.set_item_callback(n.sigma_fine_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.sigma_mid_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.sigma_coarse_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gain_id,         lambda: smart_refresh())
    dpg.set_item_callback(n.offset_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.norm_id,         lambda: smart_refresh())

def add_detail_separation(s,d):
    n = spawn_node(DetailSeparationNode, "Detail Separation", [250, 200])
    dpg.set_item_callback(n.radius_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.color_sig_id, lambda: smart_refresh())
    dpg.set_item_callback(n.boost_id,     lambda: smart_refresh())

def add_dog(s,d):
    n = spawn_node(DifferenceOfGaussiansNode, "Difference of Gaussians", [250, 200])
    dpg.set_item_callback(n.inner_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.outer_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.boost_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.norm_id,   lambda: smart_refresh())

def add_aniso_diffusion(s,d):
    n = spawn_node(AnisotropicDiffusionNode, "Anisotropic Diffusion", [250, 200])
    dpg.set_item_callback(n.iters_id, lambda: smart_refresh())
    dpg.set_item_callback(n.kappa_id, lambda: smart_refresh())
    dpg.set_item_callback(n.gamma_id, lambda: smart_refresh())
    dpg.set_item_callback(n.mode_id,  lambda: smart_refresh())

def add_soften_artifacts(s,d):
    n = spawn_node(SoftenArtifactsNode, "Soften & Dither", [250, 200])
    dpg.set_item_callback(n.feather_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.dither_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.dither_type_id, lambda: smart_refresh())
def add_edge_gravity(s,d):
    n = spawn_node(EdgeGravityNode, "Edge Gravity", [450, 300])
    dpg.set_item_callback(n.strength_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.magnet_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.iters_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.deepen_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.fade_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.ramp_mode_id, lambda: smart_refresh())

def add_distance_field(s,d):
    n = spawn_node(DistanceFieldNode, "Distance Field", [250, 200])
    def _df_mode_cb(sender, app_data):
        n._on_mode_change(sender, app_data)
        smart_refresh()
    dpg.set_item_callback(n.df_mode_id,      _df_mode_cb)
    dpg.set_item_callback(n.thresh_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.maxdist_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.target_color_id, lambda: smart_refresh())
    dpg.set_item_callback(n.color_space_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.tolerance_id,    lambda: smart_refresh())
    dpg.set_item_callback(n.norm_id,         lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,       lambda: smart_refresh())

def add_mask_border(s,d):
    n = spawn_node(MaskBorderNode, "Mask Border", [250, 200])
    dpg.set_item_callback(n.thresh_id, lambda: smart_refresh())
    dpg.set_item_callback(n.thick_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.edge_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id, lambda: smart_refresh())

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

def add_guided_filter(s,d):
    n = spawn_node(GuidedFilterNode, "Guided Filter", [450, 200])
    dpg.set_item_callback(n.expand_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.radius_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.eps_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.strength_id, lambda: smart_refresh())
    dpg.set_item_callback(n.thresh_id,   lambda: smart_refresh())
    dpg.set_item_callback(n.binary_id,   lambda: smart_refresh())

def add_selective_focus(s,d):
    n = spawn_node(SelectiveFocusNode, "Selective Sharpen / Blur", [450, 250])
    dpg.set_item_callback(n.sharpen_id,  lambda: smart_refresh())
    dpg.set_item_callback(n.blur_id,     lambda: smart_refresh())
    dpg.set_item_callback(n.softness_id, lambda: smart_refresh())
    dpg.set_item_callback(n.invert_id,   lambda: smart_refresh())

def add_ab_compare(s, d):
    n = spawn_node(ABCompareNode, "A/B Compare", [450, 250])
    def _mode_cb(sender=None, app_data=None):
        n._on_mode_change()
        smart_refresh()
    dpg.set_item_callback(n.mode_id,      _mode_cb)
    dpg.set_item_callback(n.split_pos_id, lambda: smart_refresh())
    dpg.set_item_callback(n.axis_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.line_id,      lambda: smart_refresh())
    dpg.set_item_callback(n.mix_id,       lambda: smart_refresh())
    dpg.set_item_callback(n.amplify_id,   lambda: smart_refresh())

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
def add_pen_path(s,d): spawn_node(PenPathNode, "Pen Path (Plotter)", [850, 400])
def add_edge_classic(s,d):
    n = spawn_node(EdgeFinderClassicNode, "Edge Engine (Classic)", [250, 400])
    for _id in (n.mode_id, n.param1_id, n.param2_id, n.blur_passes_id):
        dpg.set_item_callback(_id, lambda: smart_refresh())
def add_rolling_export(s,d): spawn_node(RollingWindowExporterNode, "Rolling Window Exporter", [850, 350])

def launch_photo_ranker(sender=None, app_data=None):
    """Open Photo Ranker as a separate window — runs alongside the studio."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photo_ranker.py")
    subprocess.Popen([sys.executable, script])

def toggle_fullscreen(sender=None, app_data=None):
    dpg.toggle_viewport_fullscreen()

dpg.create_viewport(title='Sculpture Logic Studio', width=1200, height=800)
dpg.setup_dearpygui()

_main_win_tag = dpg.generate_uuid()
with dpg.window(label="Digital Workbench", tag=_main_win_tag):
    with dpg.menu_bar():
        dpg.add_button(label="Reset & Play", callback=reset_and_play)
        with dpg.menu(label="Edit"):
            dpg.add_menu_item(label="Duplicate Selected  (Cmd+D)", callback=trigger_duplicate)
        with dpg.menu(label="System"):
            dpg.add_menu_item(label="Enable Processing", check=True, default_value=True, callback=toggle_processing)
            dpg.add_menu_item(label="Force Refresh",     callback=lambda: trigger_pipeline())
            dpg.add_separator()
            dpg.add_menu_item(label="Reset All Accumulators", callback=reset_all_accumulators)
            dpg.add_menu_item(label="Reset Frame Positions",  callback=reset_all_frames)
            dpg.add_menu_item(label="Reset & Play from Start", callback=reset_and_play)
            dpg.add_menu_item(label="Sync & Play Sequences",  callback=sync_and_play_sequences)
            dpg.add_separator()
            dpg.add_menu_item(label="Save Workspace (JSON)", callback=save_current_session)
            dpg.add_menu_item(label="Load Workspace (JSON)", callback=load_current_session)
            dpg.add_menu_item(label="Load Workspace from File...", callback=load_session_from_file)
        with dpg.menu(label="View"):
            dpg.add_menu_item(label="Toggle Fullscreen", callback=toggle_fullscreen)
            dpg.add_separator()
            dpg.add_menu_item(label="Help / Keyboard Controls", callback=show_controls)
            
        with dpg.menu(label="Tools"):
            dpg.add_menu_item(label="Photo Ranker", callback=launch_photo_ranker)
        with dpg.menu(label="Inputs"):
            dpg.add_menu_item(label="Pattern Gen", callback=add_gen)
            dpg.add_menu_item(label="Video File", callback=add_video)
            dpg.add_menu_item(label="Image Sequence", callback=add_seq)
        with dpg.menu(label="Vision"):
            with dpg.menu(label="Enhancement"):
                dpg.add_menu_item(label="Invert",            callback=add_invert)
                dpg.add_menu_item(label="Levels",            callback=add_levels)
                dpg.add_menu_item(label="Photo Adjust",      callback=add_photo_adjust)
                dpg.add_menu_item(label="Tint",              callback=add_tint)
                dpg.add_menu_item(label="Bilateral Filter",  callback=add_bilateral)
                dpg.add_menu_item(label="Downsample",        callback=add_downsample)
                dpg.add_menu_item(label="Upscale (Lanczos)", callback=add_upscale)
                dpg.add_menu_item(label="Fog Reveal",             callback=add_fog_reveal)
                dpg.add_menu_item(label="Multi-Scale Retinex",    callback=add_retinex)
                dpg.add_menu_item(label="Detail Separation",      callback=add_detail_separation)
                dpg.add_menu_item(label="Diff. of Gaussians",     callback=add_dog)
                dpg.add_menu_item(label="Anisotropic Diffusion",  callback=add_aniso_diffusion)
                dpg.add_menu_item(label="Soften & Dither",        callback=add_soften_artifacts)
                dpg.add_menu_item(label="Edge Gravity (Wash)",    callback=add_edge_gravity)
            with dpg.menu(label="Detection & Edges"):
                dpg.add_menu_item(label="Edge Engine",            callback=add_edge)
                dpg.add_menu_item(label="Edge Engine (Classic)",  callback=add_edge_classic)
                dpg.add_menu_item(label="Morphology",             callback=add_morph)
                dpg.add_menu_item(label="Threshold Cut",          callback=add_auto)
                dpg.add_menu_item(label="Blob Detector",          callback=add_blob_detector)
                dpg.add_menu_item(label="Contour Blob Tracker",   callback=add_contour_blob)
                dpg.add_menu_item(label="Distance Field",         callback=add_distance_field)
                dpg.add_menu_item(label="Mask Border",            callback=add_mask_border)
                dpg.add_menu_item(label="Outer Shell",            callback=add_outer_shell)
                dpg.add_menu_item(label="Contour Sampler",        callback=add_contour_sample)
            with dpg.menu(label="Transform & Utility"):
                dpg.add_menu_item(label="Rotate / Flip",     callback=add_rotate_flip)
                dpg.add_menu_item(label="Crop Tool",         callback=add_crop)
                dpg.add_menu_item(label="Image Blend (Math)",callback=add_math)
                dpg.add_menu_item(label="Frame Ramp",        callback=add_frame_ramp)
                dpg.add_menu_item(label="Frame Cap",         callback=add_frame_cap)
                dpg.add_menu_item(label="Shape Fill",        callback=add_shape_fill)
                dpg.add_menu_item(label="Ping-Pong Fill",    callback=add_ping_pong)
        with dpg.menu(label="Compositing"):
            with dpg.menu(label="Time & Accumulation"):
                dpg.add_menu_item(label="Decay Accumulator",          callback=add_decay_accum)
                dpg.add_menu_item(label="Color Decay",                callback=add_color_decay)
                dpg.add_menu_item(label="Edge Mag Accumulator",       callback=add_edge_accum)
                dpg.add_menu_item(label="Max Brightness Accumulator", callback=add_max_accum)
                dpg.add_menu_item(label="Brightness Stacker",         callback=add_brightness_accum)
                dpg.add_menu_item(label="Color Max Accumulator",      callback=add_color_max_accum)
                dpg.add_menu_item(label="Frame Filter",               callback=add_frame_filter)
                dpg.add_menu_item(label="Rolling Average",            callback=add_grouped_blend)
                dpg.add_menu_item(label="Sequential Stitch",          callback=add_seq_stitch)
                dpg.add_menu_item(label="Contact Sheet Recorder",     callback=add_snapshot)
                dpg.add_menu_item(label="Optical Flow",               callback=add_optical_flow)
                dpg.add_menu_item(label="Temporal Variance",          callback=add_temporal_variance)
                dpg.add_menu_item(label="Temporal Color Map",         callback=add_temporal_color_map)
                dpg.add_menu_item(label="Time Ghost",                 callback=add_time)
                dpg.add_menu_item(label="Slit Scan",                  callback=add_slit_scan)
            with dpg.menu(label="Color & Blend"):
                dpg.add_menu_item(label="Mask Remap",              callback=add_mask_remap)
                dpg.add_menu_item(label="Color Apply",             callback=add_color_apply)
                dpg.add_menu_item(label="Color Replace",           callback=add_color_replace)
                dpg.add_menu_item(label="Color Analysis",          callback=add_color_analysis)
                dpg.add_menu_item(label="Color Bleed",             callback=add_color_bleed)
                dpg.add_menu_item(label="Region Apply",            callback=add_region_apply)
                dpg.add_menu_item(label="Color Mask",              callback=add_color_mask)
                dpg.add_menu_item(label="Tone Band (Bracket)",     callback=add_tone_band)
                dpg.add_menu_item(label="Edge Scroll Composite",   callback=add_edge_scroll)
                dpg.add_menu_item(label="Mask Stack",              callback=add_mask_stack)
                dpg.add_menu_item(label="Mask Logic (AND/OR/NOT)", callback=add_mask_logic)
                dpg.add_menu_item(label="Random Tile Blend",       callback=add_random_tile)
                dpg.add_menu_item(label="Guided Filter (Mask Refine)", callback=add_guided_filter)
                dpg.add_menu_item(label="Selective Sharpen / Blur",    callback=add_selective_focus)
                dpg.add_menu_item(label="A/B Compare",                 callback=add_ab_compare)
                dpg.add_menu_item(label="Parameter Animator",      callback=add_param_anim)
            with dpg.menu(label="Segmentation & Frequency"):
                dpg.add_menu_item(label="CLAHE (Adaptive Contrast)", callback=add_clahe)
                dpg.add_menu_item(label="Watershed Segmentation",    callback=add_watershed)
                dpg.add_menu_item(label="K-Means Color Quantize",    callback=add_kmeans)
                dpg.add_menu_item(label="FFT Spectrum / Filter",     callback=add_fft)
            with dpg.menu(label="Distortion & Effects"):
                dpg.add_menu_item(label="Pixel Sort",    callback=add_pixel_sort)
                dpg.add_menu_item(label="Glow / Bloom",  callback=add_glow)
                dpg.add_menu_item(label="Frame Difference", callback=add_frame_diff)
                dpg.add_menu_item(label="Color Banding",    callback=add_color_banding)
                dpg.add_menu_item(label="Hue Band",         callback=add_hue_band)
            with dpg.menu(label="Behavior Engines"):
                dpg.add_menu_item(label="Cellular Automaton",     callback=add_cellular_automaton)
                dpg.add_menu_item(label="Reaction-Diffusion",     callback=add_reaction_diffusion)
        with dpg.menu(label="Outputs"):
            dpg.add_menu_item(label="Studio Hub (viewer + save)", callback=add_hub)
            dpg.add_menu_item(label="Viewer", callback=add_view)
            dpg.add_menu_item(label="Image Exporter", callback=add_image_export)
            dpg.add_menu_item(label="CSV Point Exporter", callback=add_csv_export)
            dpg.add_menu_item(label="Pixel -> Point Cloud", callback=add_geo)
            dpg.add_menu_item(label="PLY Exporter", callback=add_writer)
            dpg.add_menu_item(label="Normal PLY Exporter", callback=add_normal_ply)
            dpg.add_menu_item(label="Rolling Window Exporter", callback=add_rolling_export)
            dpg.add_menu_item(label="Contour Mesh Exporter", callback=add_contour_mesh)
            dpg.add_menu_item(label="Pen Path (Plotter)", callback=add_pen_path)

    with dpg.node_editor(callback=link_cb, delink_callback=delink_cb, tag="main_editor", minimap=True):
        pass

with dpg.handler_registry():
    dpg.add_key_press_handler(key=dpg.mvKey_Delete, callback=trigger_delete)
    dpg.add_key_press_handler(key=dpg.mvKey_Back,   callback=trigger_delete)
    dpg.add_key_press_handler(key=dpg.mvKey_D,      callback=lambda s,a: trigger_duplicate() if dpg.is_key_down(dpg.mvKey_LWin) or dpg.is_key_down(dpg.mvKey_RWin) else None)
    dpg.add_key_press_handler(key=dpg.mvKey_F11,    callback=toggle_fullscreen)

dpg.set_primary_window(_main_win_tag, True)
dpg.show_viewport()

target_fps = 30
frame_duration = 1.0 / target_fps
last_time = 0

while dpg.is_dearpygui_running():
    current_time = time.time()
    if current_time - last_time >= frame_duration:
        needs_update = False
        pipeline_idle = _pipeline_thread is None or not _pipeline_thread.is_alive()
        for n in nodes:
            if isinstance(n, VideoLoaderNode):
                if n.advance_frame(): needs_update = True
            if isinstance(n, ImageSequenceNode):
                sync_on = hasattr(n, 'sync_play_id') and dpg.get_value(n.sync_play_id)
                if sync_on and not pipeline_idle:
                    continue   # hold — wait for pipeline to finish this frame
                if n.advance_frame(): needs_update = True
        if needs_update:
            trigger_pipeline(advancing=True)
            last_time = current_time
    # Re-run the pipeline if a call arrived while the last run was busy.
    # Use _pending_advancing so a dropped frame-advance call isn't demoted to
    # advancing=False (which would cause accumulators to silently skip it).
    if _pipeline_pending and (_pipeline_thread is None or not _pipeline_thread.is_alive()):
        trigger_pipeline(advancing=_pending_advancing)
    dpg.render_dearpygui_frame()

dpg.destroy_context()