import dearpygui.dearpygui as dpg
import json
import os

class SessionManager:
    def save_session(self, filename, nodes, active_links):
        data = {
            "nodes": [],
            "links": []
        }

        # 1. SAVE NODES
        for n in nodes:
            node_data = {
                "type": n.__class__.__name__,
                "pos": dpg.get_item_pos(n.node_id),
                "label": dpg.get_item_label(n.node_id),
                "values": {} # This will store {"Threshold": 128, "Mode": "Canny"}
            }
            
            # Scan for values
            self._scan_node_values(n.node_id, node_data["values"])
            data["nodes"].append(node_data)

        # 2. SAVE LINKS
        node_id_map = [n.node_id for n in nodes]
        
        for output_id, input_id in active_links.values():
            out_node_idx = self._find_owner_index(output_id, node_id_map)
            in_node_idx = self._find_owner_index(input_id, node_id_map)
            
            out_pin_idx = self._find_pin_index(output_id, out_node_idx, node_id_map)
            in_pin_idx = self._find_pin_index(input_id, in_node_idx, node_id_map)
            
            if out_node_idx != -1 and in_node_idx != -1:
                data["links"].append({
                    "source_node": out_node_idx,
                    "source_pin": out_pin_idx,
                    "target_node": in_node_idx,
                    "target_pin": in_pin_idx
                })

        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Session saved to {filename}")

    def load_session(self, filename, node_classes):
        if not os.path.exists(filename):
            print("File not found.")
            return [], {}

        with open(filename, 'r') as f:
            data = json.load(f)

        # Clear old
        dpg.delete_item("main_editor", children_only=True)
        
        new_nodes = []
        new_links = {}

        # 1. RESTORE NODES & VALUES
        for n_data in data["nodes"]:
            class_name = n_data["type"]
            if class_name in node_classes:
                # Create Node
                node_class = node_classes[class_name]
                new_node = node_class(n_data["label"], n_data["pos"])
                new_nodes.append(new_node)
                
                # Restore Settings
                # We walk through the new node's UI items and match them by Label
                self._restore_node_values(new_node.node_id, n_data["values"])
            else:
                print(f"Unknown class: {class_name}")

        # 2. RESTORE LINKS
        for l_data in data["links"]:
            try:
                src_node = new_nodes[l_data["source_node"]]
                dst_node = new_nodes[l_data["target_node"]]
                src_pin = self._get_pin_by_index(src_node.node_id, l_data["source_pin"])
                dst_pin = self._get_pin_by_index(dst_node.node_id, l_data["target_pin"])
                
                if src_pin and dst_pin:
                    link_id = dpg.generate_uuid()
                    dpg.add_node_link(src_pin, dst_pin, parent="main_editor", tag=link_id)
                    new_links[link_id] = (src_pin, dst_pin)
            except Exception as e:
                print(f"Link Error: {e}")

        return new_nodes, new_links

    # --- SMART VALUE SCANNERS ---
    def _scan_node_values(self, node_id, values_dict):
        # Recursive walk to find input fields
        children = dpg.get_item_children(node_id, slot=1)
        if not children: return

        for item in children:
            # Check if item has a value (Slider, Input, Checkbox, Combo)
            val = dpg.get_value(item)
            label = dpg.get_item_label(item)
            
            # We only save items that have both a Value and a Label
            if val is not None and label:
                values_dict[label] = val
            
            # Recurse into groups/attributes
            self._scan_node_values(item, values_dict)

    def _restore_node_values(self, node_id, saved_values):
        # Recursive walk to find matching labels
        children = dpg.get_item_children(node_id, slot=1)
        if not children: return

        for item in children:
            label = dpg.get_item_label(item)
            
            # If this item's label exists in our saved file, update it!
            if label in saved_values:
                try:
                    dpg.set_value(item, saved_values[label])
                except:
                    pass # Ignore read-only items
            
            self._restore_node_values(item, saved_values)

    # --- PIN HELPERS ---
    def _find_owner_index(self, item_id, node_list):
        parent = dpg.get_item_parent(item_id)
        while parent:
            if parent in node_list: return node_list.index(parent)
            parent = dpg.get_item_parent(parent)
        return -1

    def _find_pin_index(self, pin_id, node_idx, node_list):
        if node_idx == -1: return 0
        node_id = node_list[node_idx]
        all_items = []
        self._flatten_children(node_id, all_items)
        pins = [x for x in all_items if dpg.get_item_type(x) == "mvAppItemType::mvNodeAttribute"]
        if pin_id in pins: return pins.index(pin_id)
        return 0

    def _get_pin_by_index(self, node_id, pin_index):
        all_items = []
        self._flatten_children(node_id, all_items)
        pins = [x for x in all_items if dpg.get_item_type(x) == "mvAppItemType::mvNodeAttribute"]
        if pin_index < len(pins): return pins[pin_index]
        return None

    def _flatten_children(self, parent, result_list):
        children = dpg.get_item_children(parent, slot=1)
        if children:
            for c in children:
                result_list.append(c)
                self._flatten_children(c, result_list)