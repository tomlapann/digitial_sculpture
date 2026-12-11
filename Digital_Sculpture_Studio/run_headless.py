#!/usr/bin/env python3
"""
run_headless.py — Batch runner for Digital Sculpture Studio workspace files.

Loads a saved workspace JSON and processes every frame through the pipeline
without opening the GUI.  Output images are saved automatically by any
ImageExporterNode that has "Batch Enabled" checked in the workspace.

After the run, open review_studio.py to compare the output folders side by side.

Usage (run from the Digital_Sculpture_Studio/ folder):
    python run_headless.py fern_coral_ca.json
    python run_headless.py fern_coral_ca.json --start 0 --end 50
    python run_headless.py fern_coral_ca.json --start 10 --end 30 --step 2

Output lands in:
    Digital_Sculpture_Studio/output_data/images/<name>_<timestamp>_seq/
"""

import sys
import os
import json
import argparse
import time
import traceback

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

import dearpygui.dearpygui as dpg

from studio_libs.base import BaseNode
from studio_libs.inputs.generators import PatternGenNode
from studio_libs.inputs.media import VideoLoaderNode, ImageSequenceNode
from studio_libs.processors.vision import (
    MorphNode, AutoThresholdNode, TimeFeedbackNode, EdgeFinderNode, CropNode,
    BlobDetectorNode, ContourBlobNode, DistanceFieldNode, InvertNode, LevelsNode,
    BilateralFilterNode, DownsampleNode, UpscaleNode, OuterShellNode,
    ContourSampleNode, FrameCapNode, ShapeFillNode, PingPongNode, FrameRampNode,
    PhotoAdjustNode, RotateFlipNode, MaskBorderNode, FogRevealNode,
    MultiScaleRetinexNode, DetailSeparationNode, DifferenceOfGaussiansNode,
    AnisotropicDiffusionNode, SoftenArtifactsNode, EdgeGravityNode,
)
from studio_libs.processors.geometry import ImageToPointCloudNode
from studio_libs.processors.math import ImageMathNode
from studio_libs.processors.compositing import (
    EdgeMagAccumulatorNode, SnapshotContactSheetNode, DecayAccumulatorNode,
    ColorMaskNode, MaxAccumulatorNode, FrameFilterNode, BrightnessAccumulatorNode,
    SequentialStitchNode, GroupedBlendNode, EdgeScrollNode, MaskStackNode,
    RandomTileBlendNode, OpticalFlowNode, TemporalVarianceNode, TemporalColorMapNode,
    ColorApplyNode, TintNode, ColorMaxAccumulatorNode, ColorDecayNode, MaskRemapNode,
    GuidedFilterNode, SelectiveFocusNode, ParamAnimNode, SlitScanNode, FrameDiffNode,
    PixelSortNode, GlowNode, ColorBandingNode, HueBandNode, CLAHENode, WatershedNode,
    KMeansQuantizeNode, FFTSpectrumNode, ToneBandNode, CellularAutomatonNode,
    ReactionDiffusionNode, ABCompareNode, RegionApplyNode, ColorReplaceNode,
    ColorAnalysisNode, ColorBleedNode, MaskLogicNode,
)
from studio_libs.outputs.viewers import ImageViewerNode, StudioHubNode
from studio_libs.outputs.writers import (
    PlyWriterNode, ImageExporterNode, CSVExporterNode, NormalPlyExporterNode,
    ContourMeshExporterNode, RollingWindowExporterNode,
)
from studio_libs.session import SessionManager
from studio_libs.processors.classic import EdgeFinderClassicNode
from studio_libs.outputs.pen_path import PenPathNode

# ─── class map ────────────────────────────────────────────────────────────────

CLASS_MAP = {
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
    "EdgeFinderClassicNode": EdgeFinderClassicNode,
    "PenPathNode": PenPathNode,
    "RollingWindowExporterNode": RollingWindowExporterNode,
    "ColorReplaceNode": ColorReplaceNode,
    "ColorAnalysisNode": ColorAnalysisNode,
    "ColorBleedNode": ColorBleedNode,
    "FogRevealNode": FogRevealNode,
    "MultiScaleRetinexNode": MultiScaleRetinexNode,
    "DetailSeparationNode": DetailSeparationNode,
    "DifferenceOfGaussiansNode": DifferenceOfGaussiansNode,
    "AnisotropicDiffusionNode": AnisotropicDiffusionNode,
    "SoftenArtifactsNode": SoftenArtifactsNode,
    "EdgeGravityNode": EdgeGravityNode,
    "MaskLogicNode": MaskLogicNode,
}

# ─── pipeline ─────────────────────────────────────────────────────────────────

# Node types that are stateful accumulators: they only process on advancing frames
_ACCUM_TYPES = (
    EdgeMagAccumulatorNode, DecayAccumulatorNode, MaxAccumulatorNode,
    BrightnessAccumulatorNode, MaskStackNode, EdgeScrollNode,
    SequentialStitchNode, ColorMaxAccumulatorNode, ColorDecayNode,
    GroupedBlendNode, TemporalVarianceNode, TemporalColorMapNode,
    OpticalFlowNode, SlitScanNode, FrameDiffNode,
)

# All processor node types (mirrors the isinstance check in app.py)
_PROCESSOR_TYPES = (
    PenPathNode,
    MorphNode, AutoThresholdNode, TimeFeedbackNode, EdgeFinderNode, CropNode,
    ImageMathNode, EdgeMagAccumulatorNode, DecayAccumulatorNode,
    SnapshotContactSheetNode, ColorMaskNode, MaxAccumulatorNode, FrameFilterNode,
    BrightnessAccumulatorNode, SequentialStitchNode, GroupedBlendNode,
    EdgeScrollNode, MaskStackNode, RandomTileBlendNode, BlobDetectorNode,
    ContourBlobNode, DistanceFieldNode, OpticalFlowNode, TemporalVarianceNode,
    TemporalColorMapNode, InvertNode, LevelsNode, BilateralFilterNode,
    ColorApplyNode, TintNode, ColorMaxAccumulatorNode, ColorDecayNode,
    MaskRemapNode, GuidedFilterNode, SelectiveFocusNode, DownsampleNode,
    UpscaleNode, OuterShellNode, ContourSampleNode, FrameCapNode, ShapeFillNode,
    PingPongNode, ParamAnimNode, FrameRampNode, PhotoAdjustNode, RotateFlipNode,
    SlitScanNode, FrameDiffNode, PixelSortNode, GlowNode, ColorBandingNode,
    HueBandNode, CLAHENode, WatershedNode, KMeansQuantizeNode, FFTSpectrumNode,
    ToneBandNode, CellularAutomatonNode, ReactionDiffusionNode, ABCompareNode,
    MaskBorderNode, RegionApplyNode, ColorReplaceNode, FogRevealNode,
    MultiScaleRetinexNode, DetailSeparationNode, DifferenceOfGaussiansNode,
    AnisotropicDiffusionNode, SoftenArtifactsNode, ColorAnalysisNode,
    ColorBleedNode, EdgeGravityNode, MaskLogicNode,
)


def _run_one_frame(nodes, active_links, force_frame_index):
    """Single pipeline pass for one frame — mirrors _run_pipeline_inner in app.py."""
    BaseNode._current_frame = force_frame_index

    logic_map = {}
    for output_id, input_id in active_links.values():
        logic_map[input_id] = output_id

    stream = {}

    # 1. LOADERS
    for n in nodes:
        if isinstance(n, PatternGenNode):
            stream[n.output_id] = n.generate()
        elif isinstance(n, (VideoLoaderNode, ImageSequenceNode)):
            stream[n.output_id] = n.get_frame(force_frame=force_frame_index)

    # 2. PROCESSORS — iterate until stable (handles dependency ordering)
    for _ in range(15):
        nodes_processed = 0
        for n in nodes:
            if not isinstance(n, _PROCESSOR_TYPES):
                continue
            if n.output_id in stream:
                continue
            try:
                # --- multi-input nodes ---
                if isinstance(n, ImageMathNode):
                    src_a = logic_map.get(n.input_a_id)
                    src_b = logic_map.get(n.input_b_id)
                    src_c = logic_map.get(n.input_c_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    val_c = stream.get(src_c)
                    a_rdy = (src_a is None) or (val_a is not None)
                    b_rdy = (src_b is None) or (val_b is not None)
                    c_rdy = (src_c is None) or (val_c is not None)
                    if a_rdy and b_rdy and c_rdy and (val_a is not None or val_b is not None):
                        stream[n.output_id] = n.process(val_a, val_b, val_c)
                        nodes_processed += 1

                elif isinstance(n, ColorApplyNode):
                    src_mask  = logic_map.get(n.mask_id)
                    src_color = logic_map.get(n.color_id)
                    val_mask  = stream.get(src_mask)
                    val_color = stream.get(src_color)
                    m_rdy = (src_mask  is None) or (val_mask  is not None)
                    c_rdy = (src_color is None) or (val_color is not None)
                    if m_rdy and c_rdy and (val_mask is not None or val_color is not None):
                        stream[n.output_id] = n.process(val_mask, val_color)
                        nodes_processed += 1

                elif isinstance(n, RegionApplyNode):
                    src_base   = logic_map.get(n.base_id)
                    src_effect = logic_map.get(n.effect_id)
                    src_mask   = logic_map.get(n.mask_id)
                    val_base   = stream.get(src_base)
                    val_effect = stream.get(src_effect)
                    val_mask   = stream.get(src_mask)
                    b_rdy = (src_base   is None) or (val_base   is not None)
                    e_rdy = (src_effect is None) or (val_effect is not None)
                    m_rdy = (src_mask   is None) or (val_mask   is not None)
                    if b_rdy and e_rdy and m_rdy and (val_base is not None or val_effect is not None):
                        stream[n.output_id] = n.process(val_base, val_effect, val_mask)
                        nodes_processed += 1

                elif isinstance(n, FogRevealNode):
                    src = logic_map.get(n.input_id)
                    val = stream.get(src)
                    if src is None or val is not None:
                        revealed, fog_density = n.process(val)
                        stream[n.output_id]    = revealed
                        stream[n.trans_out_id] = fog_density
                        nodes_processed += 1

                elif isinstance(n, MultiScaleRetinexNode):
                    src = logic_map.get(n.input_id)
                    val = stream.get(src)
                    if src is None or val is not None:
                        reflectance, illumination = n.process(val)
                        stream[n.output_id]    = reflectance
                        stream[n.illum_out_id] = illumination
                        nodes_processed += 1

                elif isinstance(n, DetailSeparationNode):
                    src = logic_map.get(n.input_id)
                    val = stream.get(src)
                    if src is None or val is not None:
                        detail, base = n.process(val)
                        stream[n.detail_id] = detail
                        stream[n.base_id]   = base
                        nodes_processed += 1

                elif isinstance(n, EdgeGravityNode):
                    src_img  = logic_map.get(n.img_id)
                    src_edge = logic_map.get(n.edge_id)
                    src_zone = logic_map.get(n.zone_id)
                    val_img  = stream.get(src_img)
                    val_edge = stream.get(src_edge)
                    val_zone = stream.get(src_zone)
                    i_rdy = (src_img  is None) or (val_img  is not None)
                    e_rdy = (src_edge is None) or (val_edge is not None)
                    z_rdy = (src_zone is None) or (val_zone is not None)
                    if i_rdy and e_rdy and z_rdy and val_img is not None:
                        stream[n.output_id] = n.process(val_img, val_edge, val_zone)
                        nodes_processed += 1

                elif isinstance(n, ColorBleedNode):
                    src_img   = logic_map.get(n.input_id)
                    src_paint = logic_map.get(n.paint_mask_id)
                    src_zone  = logic_map.get(n.mask_id)
                    val_img   = stream.get(src_img)
                    val_paint = stream.get(src_paint)
                    val_zone  = stream.get(src_zone)
                    i_rdy = (src_img   is None) or (val_img   is not None)
                    p_rdy = (src_paint is None) or (val_paint is not None)
                    z_rdy = (src_zone  is None) or (val_zone  is not None)
                    if i_rdy and p_rdy and z_rdy and val_img is not None:
                        stream[n.output_id] = n.process(val_img, val_paint, val_zone)
                        nodes_processed += 1

                elif isinstance(n, ColorAnalysisNode):
                    src = logic_map.get(n.input_id)
                    val = stream.get(src)
                    if src is None or val is not None:
                        stream[n.output_id]   = n.process(val)
                        stream[n.passthru_id] = val
                        nodes_processed += 1

                elif isinstance(n, MaskRemapNode):
                    src_a = logic_map.get(n.input_a_id)
                    src_b = logic_map.get(n.input_b_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    a_rdy = (src_a is None) or (val_a is not None)
                    b_rdy = (src_b is None) or (val_b is not None)
                    if a_rdy and b_rdy and (val_a is not None or val_b is not None):
                        stream[n.output_id] = n.process(val_a, val_b)
                        nodes_processed += 1

                elif isinstance(n, GuidedFilterNode):
                    src_mask  = logic_map.get(n.mask_id)
                    src_guide = logic_map.get(n.guide_id)
                    val_mask  = stream.get(src_mask)
                    val_guide = stream.get(src_guide)
                    m_rdy = (src_mask  is None) or (val_mask  is not None)
                    g_rdy = (src_guide is None) or (val_guide is not None)
                    if m_rdy and g_rdy and val_mask is not None:
                        stream[n.output_id] = n.process(val_mask, val_guide)
                        nodes_processed += 1

                elif isinstance(n, SelectiveFocusNode):
                    src_image = logic_map.get(n.image_id)
                    src_mask  = logic_map.get(n.mask_id)
                    val_image = stream.get(src_image)
                    val_mask  = stream.get(src_mask)
                    i_rdy = (src_image is None) or (val_image is not None)
                    m_rdy = (src_mask  is None) or (val_mask  is not None)
                    if i_rdy and m_rdy and val_image is not None:
                        stream[n.output_id] = n.process(val_image, val_mask)
                        nodes_processed += 1

                elif isinstance(n, ABCompareNode):
                    src_a = logic_map.get(n.image_a_id)
                    src_b = logic_map.get(n.image_b_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    a_rdy = (src_a is None) or (val_a is not None)
                    b_rdy = (src_b is None) or (val_b is not None)
                    if a_rdy and b_rdy and (val_a is not None or val_b is not None):
                        stream[n.output_id] = n.process(val_a, val_b)
                        nodes_processed += 1

                elif isinstance(n, MaskLogicNode):
                    src_a = logic_map.get(n.input_a_id)
                    src_b = logic_map.get(n.input_b_id)
                    val_a = stream.get(src_a)
                    val_b = stream.get(src_b)
                    a_rdy = (src_a is None) or (val_a is not None)
                    b_rdy = (src_b is None) or (val_b is not None)
                    if a_rdy and b_rdy and val_a is not None:
                        stream[n.output_id] = n.process(val_a, val_b)
                        nodes_processed += 1

                elif isinstance(n, SnapshotContactSheetNode):
                    src_before = logic_map.get(n.input_before_id)
                    src_after  = logic_map.get(n.input_after_id)
                    val_before = stream.get(src_before)
                    val_after  = stream.get(src_after)
                    if val_after is not None:
                        stream[n.output_id] = n.process(val_before, val_after)
                        nodes_processed += 1

                else:
                    # Standard single-input node
                    src_id = logic_map.get(n.input_id)
                    val = stream.get(src_id)
                    if val is not None:
                        if n.is_bypassed():
                            stream[n.output_id] = val
                        elif isinstance(n, _ACCUM_TYPES) and hasattr(n, '_last_output') and n._last_output is not None and not BaseNode._advancing:
                            stream[n.output_id] = n._last_output
                        else:
                            result = n.process(val)
                            if isinstance(n, _ACCUM_TYPES):
                                n._last_output = result
                            stream[n.output_id] = result
                        nodes_processed += 1

            except Exception:
                print(f"  [ERROR] {n.__class__.__name__}: ", end='')
                traceback.print_exc()

        if nodes_processed == 0:
            break

    # 3. GEOMETRY
    for n in nodes:
        if isinstance(n, ImageToPointCloudNode):
            src       = logic_map.get(n.input_id)
            src_color = logic_map.get(n.color_id)
            src_alpha = logic_map.get(n.alpha_id)
            val       = stream.get(src)
            if val is not None:
                stream[n.output_id] = n.process(val, stream.get(src_color), stream.get(src_alpha))

    # 4. OUTPUTS — exporters only; skip viewers (they need live DPG textures)
    for n in nodes:
        if isinstance(n, ImageExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
            elif force_frame_index == 0:
                name = dpg.get_value(n.name_id) if hasattr(n, 'name_id') else '?'
                print(f"  [WARN] ImageExporter '{name}': no data — is it connected?")
        elif isinstance(n, PlyWriterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
        elif isinstance(n, CSVExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
        elif isinstance(n, NormalPlyExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
        elif isinstance(n, ContourMeshExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)
        elif isinstance(n, RollingWindowExporterNode):
            src = logic_map.get(n.input_id)
            val = stream.get(src)
            if val is not None:
                n.process(val, frame_index=force_frame_index)


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Headless batch runner for Digital Sculpture Studio workspaces.'
    )
    parser.add_argument('workspace',
        help='Workspace JSON file — path relative to Digital_Sculpture_Studio/ or absolute')
    parser.add_argument('--start', type=int, default=None,
        help='First frame index (default: from workspace JSON)')
    parser.add_argument('--end',   type=int, default=None,
        help='Last frame index (default: from workspace JSON)')
    parser.add_argument('--step',  type=int, default=None,
        help='Frame step (default: from workspace JSON, usually 1)')
    args = parser.parse_args()

    # Resolve workspace path
    json_path = args.workspace
    if not os.path.isabs(json_path):
        json_path = os.path.join(_DIR, json_path)
    if not os.path.isfile(json_path):
        print(f"ERROR: workspace not found: {json_path}")
        sys.exit(1)

    # Read frame range from JSON before constructing any DPG items
    with open(json_path) as f:
        workspace_data = json.load(f)

    start, end, step = 0, 0, 1
    for node_data in workspace_data.get('nodes', []):
        if node_data.get('type') == 'ImageSequenceNode':
            v     = node_data.get('values', {})
            start = v.get('Start', 0)
            end   = v.get('End',   0)
            step  = v.get('Step',  1)
            break

    if args.start is not None: start = args.start
    if args.end   is not None: end   = args.end
    if args.step  is not None: step  = args.step

    frame_list = list(range(start, end + 1, step))
    total = len(frame_list)

    print(f"Workspace : {os.path.basename(json_path)}")
    print(f"Frames    : {start} → {end}  step {step}  ({total} total)")

    # ── DPG setup ────────────────────────────────────────────────────────────
    # We create a context and a minimal viewport (never shown) so that the node
    # classes can call dpg.generate_uuid() / dpg.add_* / dpg.get_value() as normal.
    dpg.create_context()
    dpg.create_viewport(title='Headless', width=1, height=1)
    dpg.setup_dearpygui()

    # Nodes attach themselves to parent="main_editor" in BaseNode.__init__
    with dpg.window(tag="__headless__"):
        dpg.add_node_editor(
            tag="main_editor",
            callback=lambda s, a: None,
            delink_callback=lambda s, a: None,
        )

    # ── load workspace ───────────────────────────────────────────────────────
    print("Loading workspace…")
    nodes, active_links = SessionManager().load_session(json_path, CLASS_MAP)
    print(f"  {len(nodes)} nodes, {len(active_links)} links")

    # Wire session getters (needed so ImageExporter can save its settings JSON)
    def _getter():
        return (nodes, active_links)
    for n in nodes:
        if isinstance(n, (StudioHubNode, ImageExporterNode, ParamAnimNode)):
            n._session_getter = _getter
        if isinstance(n, ImageSequenceNode):
            n._node_getter = lambda: nodes

    # ── pre-batch setup ──────────────────────────────────────────────────────
    # Reset exporters so each run opens a fresh timestamped output folder
    exporters = [n for n in nodes if isinstance(n, ImageExporterNode)]
    for e in exporters:
        e._seq_folder = None

    print(f"Exporters : {len(exporters)}")
    for e in exporters:
        batch_on = dpg.get_value(e.batch_id) if hasattr(e, 'batch_id') else False
        name     = dpg.get_value(e.name_id)  if hasattr(e, 'name_id')  else '?'
        print(f"  '{name}'  Batch Enabled = {batch_on}")
        if not batch_on:
            print(f"  ^ NOTE: this exporter won't save — tick 'Batch Enabled' in the workspace first")

    # Reset accumulators with "Reset on Batch" checked
    for n in nodes:
        if n.should_reset_on_batch():
            for method_name in ('reset', '_reset', 'reset_memory'):
                method = getattr(n, method_name, None)
                if callable(method):
                    method()
                    break
            n._last_output = None

    # ── run batch ────────────────────────────────────────────────────────────
    print(f"\nRunning…")
    t0 = time.time()
    BaseNode._advancing = True
    interrupted = False
    try:
        for i, frame_idx in enumerate(frame_list):
            t_frame = time.time()
            _run_one_frame(nodes, active_links, force_frame_index=frame_idx)
            elapsed = time.time() - t_frame
            pct = (i + 1) / total * 100
            print(f"  [{i+1:04d}/{total}]  frame {frame_idx:04d}  {elapsed:.2f}s  ({pct:.0f}%)", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted.")
    finally:
        BaseNode._advancing = False

    total_time = time.time() - t0
    if not interrupted:
        print(f"\nDone — {total} frames in {total_time:.1f}s  ({total_time/total:.2f}s/frame)")

    out_base = os.path.join(_DIR, "output_data", "images")
    print(f"Output    : {out_base}/")

    # Pen Path nodes: plan the plot from the frames they collected
    for n in nodes:
        if isinstance(n, PenPathNode) and not interrupted and dpg.get_value(n.ui['autosave']):
            n._session_getter = lambda: (nodes, active_links)
            n.plan_and_save()

    dpg.destroy_context()


if __name__ == '__main__':
    main()
