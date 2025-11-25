import dearpygui.dearpygui as dpg
# IMPORTS
from studio_libs.inputs.generators import PatternGenNode
from studio_libs.inputs.media import VideoLoaderNode, ImageSequenceNode
from studio_libs.processors.vision import MorphNode, AutoThresholdNode, TimeFeedbackNode
from studio_libs.processors.geometry import ImageToPointCloudNode
from studio_libs.outputs.viewers import ImageViewerNode
from studio_libs.outputs.writers import PlyWriterNode

dpg.create_context()
nodes = [] 
active_links = {} 

# --- LINKING (FIXED) ---
def link_cb(sender, app_data):
    # FIX: We only unpack 2 items (Output, Input)
    output_id, input_id = app_data
    
    # We generate a unique ID for the wire ourselves
    link_id = dpg.generate_uuid()
    
    dpg.add_node_link(output_id, input_id, parent=sender, tag=link_id)
    active_links[link_id] = (output_id, input_id)
    run_pipeline()

def delink_cb(sender, app_data):
    # app_data is just the link_id
    dpg.delete_item(app_data)
    if app_data in active_links:
        del active_links[app_data]
    run_pipeline()

def trigger_delete():
    # 1. Links
    for link_id in dpg.get_selected_links("main_editor"):
        dpg.delete_item(link_id)
        if link_id in active_links:
            del active_links[link_id]
            
    # 2. Nodes
    for node_id in dpg.get_selected_nodes("main_editor"):
        dpg.delete_item(node_id)
        global nodes
        nodes = [n for n in nodes if n.node_id != node_id]
        
    run_pipeline()

# --- THE BATCH LOOP ---
def execute_batch(sender, app_data, user_data):
    video_node = user_data
    start = dpg.get_value(video_node.batch_start_id)
    end = dpg.get_value(video_node.batch_end_id)
    step = dpg.get_value(video_node.batch_step_id)
    
    print(f"--- BATCHING FRAMES {start} -> {end} ---")
    
    for frame_idx in range(start, end + 1, step):
        run_pipeline(force_frame_index=frame_idx)
        dpg.render_dearpygui_frame() # Force UI update
        
    print("--- COMPLETE ---")

# --- PIPELINE ---
def run_pipeline(force_frame_index=None):
    # Rebuild logic map: { Input_ID : Output_ID }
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
    for n in nodes:
        if isinstance(n, MorphNode) or isinstance(n, AutoThresholdNode) or isinstance(n, TimeFeedbackNode):
            source_id = logic_map.get(n.input_id)
            input_data = stream.get(source_id)
            if input_data is not None:
                stream[n.output_id] = n.process(input_data)

    # 3. GEOMETRY
    for n in nodes:
        if isinstance(n, ImageToPointCloudNode):
            source_id = logic_map.get(n.input_id)
            input_data = stream.get(source_id)
            if input_data is not None:
                stream[n.output_id] = n.process(input_data)

    # 4. OUTPUTS
    for n in nodes:
        if isinstance(n, ImageViewerNode):
            source_id = logic_map.get(n.input_id)
            input_data = stream.get(source_id)
            n.update_image(input_data)
        if isinstance(n, PlyWriterNode):
            source_id = logic_map.get(n.input_id)
            input_data = stream.get(source_id)
            if input_data is not None:
                n.process(input_data, frame_index=force_frame_index)

# --- SPAWNERS ---
def add_gen(s,d): nodes.append(PatternGenNode("Pattern Gen", [50, 50])); run_pipeline()
def add_video(s,d): 
    n = VideoLoaderNode("Video Loader", [50, 200])
    nodes.append(n)
    dpg.set_item_callback(n.scrub_id, lambda: run_pipeline())
    dpg.set_item_callback(n.batch_btn_id, execute_batch, user_data=n)

def add_seq(s,d): 
    n = ImageSequenceNode("Img Sequence", [50, 350])
    nodes.append(n); dpg.set_item_callback(n.scrub_id, lambda: run_pipeline())

def add_morph(s,d): 
    n = MorphNode("Vision Tool", [250, 50])
    nodes.append(n); dpg.set_item_callback(n.mode_id, lambda: run_pipeline()); dpg.set_item_callback(n.iter_id, lambda: run_pipeline())
def add_auto(s,d): 
    n = AutoThresholdNode("Auto-Exposure", [250, 150])
    nodes.append(n); dpg.set_item_callback(n.bias_id, lambda: run_pipeline())
def add_time(s,d): 
    n = TimeFeedbackNode("Time Ghost", [250, 250])
    nodes.append(n); dpg.set_item_callback(n.factor_id, lambda: run_pipeline()); dpg.set_item_callback(n.reset_id, lambda: run_pipeline())

def add_view(s,d): nodes.append(ImageViewerNode("Viewer", [450, 50]))
def add_geo(s,d): 
    n = ImageToPointCloudNode("Pixel -> Point", [450, 200])
    nodes.append(n); dpg.set_item_callback(n.height_id, lambda: run_pipeline())
def add_writer(s,d): nodes.append(PlyWriterNode("PLY Exporter", [650, 200]))

# --- SETUP ---
dpg.create_viewport(title='Sculpture Logic Studio', width=1200, height=800)
dpg.setup_dearpygui()

with dpg.window(label="Digital Workbench", width=1200, height=800):
    with dpg.menu_bar():
        with dpg.menu(label="Inputs"):
            dpg.add_menu_item(label="Pattern Gen", callback=add_gen)
            dpg.add_menu_item(label="Video File", callback=add_video)
            dpg.add_menu_item(label="Image Sequence", callback=add_seq)
        with dpg.menu(label="Vision"):
            dpg.add_menu_item(label="Morphology", callback=add_morph)
            dpg.add_menu_item(label="Auto-Exposure", callback=add_auto)
            dpg.add_menu_item(label="Time Ghost", callback=add_time)
        with dpg.menu(label="Outputs"):
            dpg.add_menu_item(label="Viewer", callback=add_view)
            dpg.add_menu_item(label="Pixel -> Point Cloud", callback=add_geo)
            dpg.add_menu_item(label="PLY Exporter", callback=add_writer)

    with dpg.node_editor(callback=link_cb, delink_callback=delink_cb, tag="main_editor"):
        pass

with dpg.handler_registry():
    dpg.add_key_press_handler(key=dpg.mvKey_Delete, callback=trigger_delete)
    dpg.add_key_press_handler(key=dpg.mvKey_Back, callback=trigger_delete)

dpg.show_viewport()
dpg.start_dearpygui()
dpg.destroy_context()