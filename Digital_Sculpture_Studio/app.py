import dearpygui.dearpygui as dpg
from studio_libs.inputs.generators import PatternGenNode
from studio_libs.processors.vision import MorphNode, AutoThresholdNode
from studio_libs.outputs.viewers import ImageViewerNode
# NEW IMPORTS
from studio_libs.processors.geometry import ImageToPointCloudNode
from studio_libs.outputs.writers import PlyWriterNode

dpg.create_context()
nodes = [] 
links = {} 

def link_cb(sender, app_data):
    dpg.add_node_link(app_data[0], app_data[1], parent=sender)
    links[app_data[1]] = app_data[0] 
    run_pipeline()

def delink_cb(sender, app_data):
    dpg.delete_item(app_data)
    links.clear() 
    run_pipeline()

def run_pipeline(sender=None, data=None):
    stream = {}

    # 1. GENERATE
    for n in nodes:
        if isinstance(n, PatternGenNode):
            stream[n.output_id] = n.generate()

    # 2. PROCESS (Vision)
    for n in nodes:
        if isinstance(n, MorphNode) or isinstance(n, AutoThresholdNode):
            source_id = links.get(n.input_id)
            input_data = stream.get(source_id)
            if input_data is not None:
                stream[n.output_id] = n.process(input_data)

    # 3. PROCESS (Geometry) -- NEW!
    for n in nodes:
        if isinstance(n, ImageToPointCloudNode):
            source_id = links.get(n.input_id)
            input_data = stream.get(source_id)
            if input_data is not None:
                # Converts Image Array -> Point List
                stream[n.output_id] = n.process(input_data)

    # 4. OUTPUTS
    for n in nodes:
        if isinstance(n, ImageViewerNode):
            source_id = links.get(n.input_id)
            input_data = stream.get(source_id)
            n.update_image(input_data)
            
        if isinstance(n, PlyWriterNode):
            source_id = links.get(n.input_id)
            # This node needs GEOMETRY data, not Image data
            input_data = stream.get(source_id)
            n.current_geometry = input_data

# --- SPAWNERS ---
def add_gen(s,d): nodes.append(PatternGenNode("Pattern Gen", [50, 50])); run_pipeline()
def add_morph(s,d): 
    n = MorphNode("Vision Tool", [250, 50])
    nodes.append(n); dpg.set_item_callback(n.mode_id, run_pipeline); dpg.set_item_callback(n.iter_id, run_pipeline)
def add_auto(s,d): 
    n = AutoThresholdNode("Auto-Exposure", [250, 150])
    nodes.append(n); dpg.set_item_callback(n.bias_id, run_pipeline)
def add_view(s,d): nodes.append(ImageViewerNode("Viewer", [450, 50]))

# NEW SPAWNERS
def add_geo(s,d): 
    n = ImageToPointCloudNode("Pixel -> Point", [450, 200])
    nodes.append(n); dpg.set_item_callback(n.height_id, run_pipeline)
def add_writer(s,d): nodes.append(PlyWriterNode("PLY Exporter", [650, 200]))

# --- UI SETUP ---
dpg.create_viewport(title='Sculpture Logic Studio', width=1200, height=800)
dpg.setup_dearpygui()

with dpg.window(label="Digital Workbench", width=1200, height=800):
    with dpg.menu_bar():
        with dpg.menu(label="Tools"):
            dpg.add_menu_item(label="1. Pattern Gen", callback=add_gen)
            dpg.add_menu_item(label="2. Vision Tool", callback=add_morph)
            dpg.add_menu_item(label="2. Auto-Exposure", callback=add_auto)
            dpg.add_menu_item(label="3. Viewer", callback=add_view)
        with dpg.menu(label="3D"):
            dpg.add_menu_item(label="Pixel -> Point Cloud", callback=add_geo)
            dpg.add_menu_item(label="PLY Exporter", callback=add_writer)

    with dpg.node_editor(callback=link_cb, delink_callback=delink_cb, tag="main_editor"):
        pass

dpg.show_viewport()
dpg.start_dearpygui()
dpg.destroy_context()