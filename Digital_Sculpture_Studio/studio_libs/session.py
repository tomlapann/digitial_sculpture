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
                    "target_pin": in_pin_idx,
                    # Which output / input this is, counting only pins of that kind. Unlike the raw pin index,
                    # this survives nodes gaining new controls, so files keep loading after node updates.
                    "source_out": self._typed_ordinal(output_id, node_id_map[out_node_idx], dpg.mvNode_Attr_Output),
                    "target_in": self._typed_ordinal(input_id, node_id_map[in_node_idx], dpg.mvNode_Attr_Input),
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
        by_index = []   # file node index -> created node (None if the type is unknown), so links still line up

        # 1. RESTORE NODES & VALUES
        for n_data in data["nodes"]:
            class_name = n_data["type"]
            # Workspaces saved before the July 2026 Edge Engine rewrite carry its old sliders; load those into the
            # April copy of the node so they come out the way they did.
            if (class_name == "EdgeFinderNode" and "EdgeFinderClassicNode" in node_classes
                    and any(k in n_data.get("values", {}) for k in ("Val 1  / Threshold", "Val 2  / Min Votes"))):
                class_name = "EdgeFinderClassicNode"
                print(f"  '{n_data.get('label')}' has the old Edge Engine settings: loading it as Edge Engine (Classic)")
            if class_name in node_classes:
                # Create Node
                node_class = node_classes[class_name]
                new_node = node_class(n_data["label"], n_data["pos"])
                new_nodes.append(new_node)
                by_index.append(new_node)

                # Restore Settings
                # We walk through the new node's UI items and match them by Label
                self._restore_node_values(new_node.node_id, n_data["values"])
            else:
                by_index.append(None)
                print(f"Unknown class: {class_name}")

        # 2. RESTORE LINKS
        for l_data in data["links"]:
            try:
                src_node = by_index[l_data["source_node"]]
                dst_node = by_index[l_data["target_node"]]
                if src_node is None or dst_node is None:
                    continue
                src_pin = self._resolve_pin(src_node, l_data, "out")
                dst_pin = self._resolve_pin(dst_node, l_data, "in")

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

    def _pins(self, node_id):
        all_items = []
        self._flatten_children(node_id, all_items)
        return [x for x in all_items if dpg.get_item_type(x) == "mvAppItemType::mvNodeAttribute"]

    def _pin_kind(self, pin):
        try:
            return dpg.get_item_configuration(pin).get("attribute_type")
        except Exception:
            return None

    def _typed_ordinal(self, pin_id, node_id, kind):
        typed = [p for p in self._pins(node_id) if self._pin_kind(p) == kind]
        return typed.index(pin_id) if pin_id in typed else 0

    def _resolve_pin(self, node, l_data, role):
        """Find the pin a saved link refers to. Prefers the role-based ordinal (new files); otherwise uses the
        saved raw index, and if that now lands on a control (the node gained Bypass / Reset on Batch since the
        file was saved) moves to the next pin of the right kind."""
        kind = dpg.mvNode_Attr_Output if role == "out" else dpg.mvNode_Attr_Input
        pins = self._pins(node.node_id)
        typed = [p for p in pins if self._pin_kind(p) == kind]
        if not typed:
            return None
        key_ord, key_idx = ("source_out", "source_pin") if role == "out" else ("target_in", "target_pin")
        if key_ord in l_data and 0 <= l_data[key_ord] < len(typed):
            return typed[l_data[key_ord]]
        idx = l_data.get(key_idx, 0)
        if 0 <= idx < len(pins) and self._pin_kind(pins[idx]) == kind:
            return pins[idx]
        after = [p for p in typed if pins.index(p) >= idx]
        pin = after[0] if after else typed[-1]
        print(f"  Link fixed: {dpg.get_item_label(node.node_id)} {'output' if role == 'out' else 'input'} pin {idx} -> {pins.index(pin)}")
        return pin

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