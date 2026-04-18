import dearpygui.dearpygui as dpg
import textwrap

class BaseNode:
    # Class-level flag: True only when a real frame advance or batch run is in
    # progress. Accumulator nodes check this so they don't stack up on every
    # slider-drag refresh.
    _advancing = False

    def __init__(self, label, pos):
        self.node_id = dpg.generate_uuid()
        self.bypass_id = None
        # All nodes attach to "main_editor"
        with dpg.node(label=label, pos=pos, tag=self.node_id, parent="main_editor"):
            self.build_ui()
            self._add_info_button()

    def _add_info_button(self):
        """Add a small ? button at the top of the node that pops up the docstring."""
        raw = (self.__class__.__doc__ or "No description available.").strip()
        # Dedent and clean up indentation from class-level docstrings
        doc = textwrap.dedent(raw).strip()

        def _show(s=None, d=None):
            win_id = dpg.generate_uuid()
            title  = f"  {self.__class__.__name__.replace('Node', '')}  —  Info"
            with dpg.window(label=title, modal=True, tag=win_id,
                            width=440, height=380, no_scrollbar=False):
                dpg.add_text(doc, wrap=420)
                dpg.add_separator()
                dpg.add_button(
                    label="Close",
                    width=80,
                    callback=lambda: dpg.delete_item(win_id)
                )

        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_button(label=" ? ", callback=_show, width=28)

    def build_ui(self):
        pass

    def add_bypass_control(self):
        """Add a Bypass checkbox to the node. Call near the end of build_ui(),
        just before the output pin, so it sits at the bottom of the controls."""
        self.bypass_id = dpg.generate_uuid()
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_checkbox(label="Bypass", tag=self.bypass_id)

    def is_bypassed(self):
        """Return True if this node's Bypass checkbox is ticked."""
        if self.bypass_id is not None:
            try:
                return dpg.get_value(self.bypass_id)
            except Exception:
                pass
        return False