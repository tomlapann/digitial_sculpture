import dearpygui.dearpygui as dpg

class BaseNode:
    def __init__(self, label, pos):
        self.node_id = dpg.generate_uuid()
        # All nodes attach to "main_editor"
        with dpg.node(label=label, pos=pos, tag=self.node_id, parent="main_editor"):
            self.build_ui()

    def build_ui(self):
        pass