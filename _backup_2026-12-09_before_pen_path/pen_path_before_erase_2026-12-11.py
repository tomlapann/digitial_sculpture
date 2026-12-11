"""
Pen Path (Plotter)
------------------
Turns the marks flowing through the pipeline into a pen-plotter drawing that stays down as much as possible.

Wire it to the same image that feeds your Mask Stack (the "marks"). During a batch it collects, for every
frame, the outlines where the image crosses Outline Threshold — the same edges Mask Stack builds its drawing
from. Its output is a live paper preview: connect a Viewer to watch the plot build up frame by frame.

Finding the best frames: run a batch over a generous range once, then change From / To / Every Nth and watch
the preview redraw from the stored frames — no need to rerun the pipeline. When it looks right, press
"Plan & Save Now" (or leave "Save at End of Batch" ticked).

Crop & size (also work after a batch — every frame is kept at full size, so the preview re-traces):
  Crop Left / Top / Width / Height — the part of the image to plot, as fractions (0–1) like the Crop Tool.
    A small crop is traced at full detail, not blown up from the whole frame.
  Drawing Size (%) — 100 fills the paper inside the margins; 50 draws it half as wide and tall, centred.
  Type a value and press Enter. The status line shows the drawing size, the ink length and the pen-down time
  before you plan, so you can trim a long plot first.

How the plan keeps the pen down:
  1. The canvas border is drawn first.
  2. Frames are drawn in time order. Each outline is a closed loop, so the pen enters at the point nearest to
     it and finishes where it started.
  3. To reach the next outline the pen rides over ink that is already on the paper (earlier outlines, the
     border) — invisible, because the line is already there. Gaps up to "Bridge Gaps" are crossed pen-down.
  4. It lifts only when nothing connects. "Ride Around Border" lets it travel the long way round the border
     instead of lifting across empty space.

Saves to output_data/plots/<name>_<time>/: <name>.gcode (X0 Y0 = paper lower-left, Z0 = pen touching
the paper, no spindle commands), <name>.svg, paper preview, route map (blue = riding on ink, red = bridges,
green = lifts) and plan.json with the settings and numbers.
"""
import os
import json
import time

import cv2
import numpy as np
import dearpygui.dearpygui as dpg

from ..base import BaseNode

PAPERS = {"12 x 18 in": (304.8, 457.2), "11 x 17 in": (279.4, 431.8), "9 x 12 in": (228.6, 304.8),
          "18 x 24 in": (457.2, 609.6), "Letter": (215.9, 279.4), "A3": (297.0, 420.0), "A4": (210.0, 297.0)}
WORK_W = 1296          # outlines are traced at this width (or the frame width if smaller; crops are scaled up to it)
RAW_W = 1920           # frames are kept up to this width, so threshold / crop can change after a batch
RAW_BUDGET = 3.0e9     # bytes of kept frames (about 1,400 HD frames); later frames can't be re-traced
FULL = (0.0, 0.0, 1.0, 1.0)
GRID = 0.5             # mm, navigation grid for riding on ink
LOCAL_REACH = 80.0     # mm, normal search for a pen-down route
BORDER_REACH = 900.0   # mm, longest ride allowed when riding around the border


# ─── tracing ───────────────────────────────────────────────────────────────────

def crop_box(w, h, crop):
    """Pixel box (x0, y0, x1, y1) for a crop given as fractions (left, top, width, height)."""
    l, t, cw, ch = crop
    l, t = min(max(l, 0.0), 0.98), min(max(t, 0.0), 0.98)
    x0, y0 = int(round(l * w)), int(round(t * h))
    x1 = min(w, max(x0 + 2, int(round((l + max(cw, 0.01)) * w))))
    y1 = min(h, max(y0 + 2, int(round((t + max(ch, 0.01)) * h))))
    return x0, y0, x1, y1


def work_size(w, h, crop=FULL):
    """Tracing size (work pixels) for a frame w x h with this crop."""
    cropped = tuple(crop) != FULL
    if cropped:
        x0, y0, x1, y1 = crop_box(w, h, crop)
        w, h = x1 - x0, y1 - y0
    ww = min(WORK_W, w * 4) if cropped else min(WORK_W, w)      # a small crop is scaled up so its outlines stay smooth
    return ww, max(1, round(h * ww / w))


def frame_outlines(img, threshold, bright, crop=FULL):
    """Closed outlines (work pixels, float32 Nx2) where the image crosses the threshold."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    g = g.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    ww, wh = work_size(g.shape[1], g.shape[0], crop)
    if tuple(crop) != FULL:
        x0, y0, x1, y1 = crop_box(g.shape[1], g.shape[0], crop)
        g = g[y0:y1, x0:x1]
    h, w = g.shape[:2]
    if (ww, wh) != (w, h):
        g = cv2.resize(g, (ww, wh), interpolation=cv2.INTER_AREA if ww < w else cv2.INTER_LINEAR)
    b = (g > threshold) if bright else (g < threshold)
    cs, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2).astype(np.float32)
        if len(c) >= 3:
            out.append(c)
    return out, (ww, wh)


class Sheet:
    """Paper layout: work pixels -> paper mm (y up, origin lower-left)."""
    def __init__(self, work_size, cfg):
        self.ww, self.wh = work_size
        self.pw, self.ph = cfg['paper_w'], cfg['paper_h']
        m = cfg['margin']
        fit = min((self.pw - 2 * m) / self.ww, (self.ph - 2 * m) / self.wh)
        self.s = fit * min(max(cfg.get('size', 100.0), 1.0), 100.0) / 100.0
        self.ox = (self.pw - self.ww * self.s) / 2
        self.oy = (self.ph - self.wh * self.s) / 2

    def to_paper(self, xy):
        return np.column_stack([self.ox + xy[:, 0] * self.s, self.oy + (self.wh - xy[:, 1]) * self.s])

    def border(self):
        x0, y0, x1, y1 = self.ox, self.oy, self.ox + self.ww * self.s, self.oy + self.wh * self.s
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])


def poly_len(p):
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


# ─── planning ──────────────────────────────────────────────────────────────────

def plan(frames, work_size, cfg, log=print):
    """frames: list (time order) of outline lists. Returns (moves, stats); moves = [(kind, Nx2 mm)],
    kind in draw | retrace | bridge | lift."""
    sh = Sheet(work_size, cfg)
    PW, PH = sh.pw, sh.ph
    GW, GH = int(PW / GRID) + 1, int(PH / GRID) + 1
    ink = np.zeros((GH, GW), np.uint8)
    hop, min_len = cfg['bridge'], cfg['min_len']

    def g(pt):
        return int(round(pt[0] / GRID)), int(round((PH - pt[1]) / GRID))

    def stamp(poly):
        cv2.polylines(ink, [np.array([g(p) for p in poly], np.int32)], False, 1, 1)

    def ride(P, Q, reach):
        (pc, pr), (qc, qr) = g(P), g(Q)
        if reach > LOCAL_REACH:
            c0, c1, r0, r1 = 0, GW, 0, GH
        else:
            m = int(LOCAL_REACH / GRID / 2) + 4
            c0, c1 = max(0, min(pc, qc) - m), min(GW, max(pc, qc) + m + 1)
            r0, r1 = max(0, min(pr, qr) - m), min(GH, max(pr, qr) + m + 1)
        win = ink[r0:r1, c0:c1]
        tgt = np.zeros_like(win)
        cv2.circle(tgt, (qc - c0, qr - r0), max(1, int(hop / GRID)), 1, -1)
        tgt &= win
        if not tgt.any():
            return None
        if not (0 <= pr - r0 < win.shape[0] and 0 <= pc - c0 < win.shape[1]):
            return None
        dil = cv2.dilate(win, np.ones((3, 3), np.uint8))
        if not dil[pr - r0, pc - c0]:
            return None
        _, lab = cv2.connectedComponents(dil, connectivity=8)
        if not np.any(lab[tgt == 1] == lab[pr - r0, pc - c0]):
            return None
        step = np.full(win.shape, -1, np.int32)
        front = np.zeros_like(win); front[pr - r0, pc - c0] = 1; step[pr - r0, pc - c0] = 0
        k = np.ones((3, 3), np.uint8); hit = None
        for i in range(1, int(reach / GRID) + 1):
            new = cv2.dilate(front, k) & dil & (step < 0).astype(np.uint8)
            if not new.any():
                return None
            step[new == 1] = i; front = new
            h = np.argwhere(new & tgt)
            if len(h):
                hit = h[0]; break
        if hit is None:
            return None
        r, c = hit; path = [(c, r)]
        while step[r, c] > 0:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < step.shape[0] and 0 <= cc < step.shape[1] and step[rr, cc] == step[r, c] - 1:
                    r, c = rr, cc; break
            path.append((c, r))
        path.reverse()
        pts = np.array([[(c + c0) * GRID, PH - (r + r0) * GRID] for c, r in path], np.float32)
        pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), GRID * 0.6, False).reshape(-1, 2)
        return np.vstack([P, pts[1:], Q])

    moves = []
    st = dict(outlines=0, lifts=0, bridges=0, rides=0, draw_mm=0.0, ride_mm=0.0, bridge_mm=0.0, lift_mm=0.0)
    pos = np.array([sh.ox, sh.oy])
    if cfg['border']:
        b = sh.border(); moves.append(('draw', b)); stamp(b); st['draw_mm'] += poly_len(b); pos = b[-1]
    t0 = time.time()
    for fi, outlines in enumerate(frames):
        loops = [p for p in (sh.to_paper(o) for o in outlines) if poly_len(np.vstack([p, p[:1]])) >= min_len]
        left = list(range(len(loops)))
        while left:
            dists = {i: np.hypot(*(loops[i] - pos).T) for i in left}
            near = sorted(left, key=lambda i: dists[i].min())[:6]
            best = None
            for n_try, i in enumerate(near):
                j = int(np.argmin(dists[i])); Q = loops[i][j]; d = float(dists[i][j])
                if d <= hop:
                    best = (d, 'bridge', np.array([pos, Q]), i, j); break
                path = ride(pos, Q, LOCAL_REACH) if (d < LOCAL_REACH and n_try < 4) else None
                if path is not None:
                    ln = poly_len(path)
                    if best is None or ln < best[0]:
                        best = (ln, 'retrace', path, i, j)
                    if ln <= 3 * d + 10:
                        break
                elif best is None or d + 60.0 < best[0]:
                    best = (d + 60.0, 'lift', np.array([pos, Q]), i, j)
            if best[1] == 'lift' and cfg['ride_border']:
                _, _, _, i2, j2 = best
                path = ride(pos, loops[i2][j2], BORDER_REACH)
                if path is not None:
                    best = (0, 'retrace', path, i2, j2)
            _, how, path, i, j = best
            ln = poly_len(path)
            if ln > 0:
                moves.append((how, path))
                if how == 'lift': st['lifts'] += 1; st['lift_mm'] += ln
                elif how == 'retrace': st['rides'] += 1; st['ride_mm'] += ln
                else: st['bridges'] += 1; st['bridge_mm'] += ln
            L = np.vstack([loops[i][j:], loops[i][:j + 1]])
            moves.append(('draw', L)); stamp(L)
            st['outlines'] += 1; st['draw_mm'] += poly_len(L); pos = L[-1]; left.remove(i)
        if fi % 10 == 0:
            log(f"  Pen Path: frame {fi + 1}/{len(frames)}, lifts so far {st['lifts']}, {time.time() - t0:.0f}s")
    lift_s = 2 * abs(cfg['z_up'] - cfg['z_down']) / max(cfg['z_feed'], 1) * 60
    minutes = ((st['draw_mm'] + st['bridge_mm']) / max(cfg['feed'], 1) + st['ride_mm'] / max(cfg['ride_feed'], 1)
               + st['lift_mm'] / 4000 + st['lifts'] * lift_s / 60)
    st.update(frames=len(frames), hours=round(minutes / 60, 2),
              lifts_if_every_outline_lifted=st['outlines'], drawing_mm=[round(sh.ww * sh.s, 1), round(sh.wh * sh.s, 1)])
    return moves, st


# ─── writing ───────────────────────────────────────────────────────────────────

def render(moves, cfg, ppm, routes=False):
    PW, PH = cfg['paper_w'], cfg['paper_h']
    img = np.full((int(PH * ppm), int(PW * ppm), 3), 255, np.uint8)
    wpx = max(1, round(cfg['pen'] * ppm))
    for kind, pts in moves:
        p = np.column_stack([pts[:, 0] * ppm, (PH - pts[:, 1]) * ppm]).round().astype(np.int32)
        if routes:
            col = {'draw': (70, 70, 70), 'retrace': (220, 120, 0), 'bridge': (0, 0, 230), 'lift': (0, 170, 0)}[kind]   # OpenCV colours are B, G, R
            cv2.polylines(img, [p], False, col, 1 if kind == 'draw' else 2, cv2.LINE_AA)
        elif kind in ('draw', 'bridge'):
            cv2.polylines(img, [p], False, (25, 25, 25), wpx, cv2.LINE_AA)
    return img


def write_plot(folder, name, moves, stats, cfg):
    os.makedirs(folder, exist_ok=True)
    PW, PH = cfg['paper_w'], cfg['paper_h']
    zd, zu = cfg['z_down'], cfg['z_up']
    with open(os.path.join(folder, f'{name}.gcode'), 'w') as fh:
        fh.write(f'; Pen Path plot "{name}": {stats["frames"]} frames, {stats["outlines"]} outlines, {stats["lifts"]} lifts, about {stats["hours"]} h\n'
                 f'; paper {PW} x {PH} mm. X0 Y0 = lower-left corner of the paper. Z0 = pen tip touching the paper.\n'
                 f'; draw at Z{zd}, lift to Z{zu}. No spindle commands: take the bit out and unplug the router.\n'
                 f'G21 G90 G17\nG0 Z{zu:.3f}\n')
        down = False
        for kind, pts in moves:
            if kind == 'lift':
                fh.write(f'G0 Z{zu:.3f}\nG0 X{pts[-1][0]:.3f} Y{pts[-1][1]:.3f}\n'); down = False
                continue
            if not down:
                fh.write(f'G0 X{pts[0][0]:.3f} Y{pts[0][1]:.3f}\nG1 Z{zd:.3f} F{cfg["z_feed"]:.0f}\n'); down = True
            f = cfg['ride_feed'] if kind == 'retrace' else cfg['feed']
            fh.write(''.join(f'G1 X{x:.3f} Y{y:.3f} F{f:.0f}\n' for x, y in pts[1:]))
        fh.write(f'G0 Z{zu:.3f}\nG0 X0 Y0\nM2\n')
    with open(os.path.join(folder, f'{name}.svg'), 'w') as fh:
        fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{PW}mm" height="{PH}mm" viewBox="0 0 {PW} {PH}">'
                 f'<g fill="none" stroke="#000" stroke-width="{cfg["pen"]}" stroke-linecap="round" stroke-linejoin="round">\n')
        for kind, pts in moves:
            if kind in ('draw', 'bridge'):
                fh.write('<path d="M' + 'L'.join(f'{x:.2f} {PH - y:.2f}' for x, y in pts) + '"/>\n')
        fh.write('</g></svg>\n')
    cv2.imwrite(os.path.join(folder, f'{name}_paper.png'), render(moves, cfg, 4))
    cv2.imwrite(os.path.join(folder, f'{name}_routes.png'), render(moves, cfg, 3, routes=True))
    with open(os.path.join(folder, 'plan.json'), 'w') as fh:
        json.dump(dict(settings=cfg, stats={k: (round(v, 1) if isinstance(v, float) else v) for k, v in stats.items()}), fh, indent=1)


# ─── node ──────────────────────────────────────────────────────────────────────

class PenPathNode(BaseNode):
    __doc__ = __doc__

    def build_ui(self):
        ids = ['input', 'output', 'name', 'thresh', 'bright', 'from', 'to', 'every', 'paper', 'orient', 'margin', 'pen',
               'crop_l', 'crop_t', 'crop_w', 'crop_h', 'size',
               'min_len', 'bridge', 'border', 'ride', 'z_down', 'z_up', 'feed', 'ride_feed', 'z_feed', 'autosave', 'status']
        self.ui = {k: dpg.generate_uuid() for k in ids}
        self.input_id, self.output_id = self.ui['input'], self.ui['output']
        u = self.ui
        redraw = lambda s=None, d=None: self._mark_dirty()

        with dpg.node_attribute(tag=self.input_id, attribute_type=dpg.mvNode_Attr_Input):
            dpg.add_text("Marks In")
        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
            dpg.add_text("Pen Path (Plotter)")
            dpg.add_separator()
            dpg.add_input_text(label="Name", default_value="pen_plot", width=140, tag=u['name'])
            dpg.add_slider_float(label="Outline Threshold", default_value=0.5, min_value=0.0, max_value=1.0, width=140, tag=u['thresh'], callback=redraw)
            dpg.add_checkbox(label="Marks Are Bright", default_value=True, tag=u['bright'], callback=redraw)
            dpg.add_text("Frames to plot")
            dpg.add_input_int(label="From Frame", default_value=0, width=100, tag=u['from'], callback=redraw)
            dpg.add_input_int(label="To Frame (-1 = all)", default_value=-1, width=100, tag=u['to'], callback=redraw)
            dpg.add_input_int(label="Every Nth Frame", default_value=1, min_value=1, min_clamped=True, width=100, tag=u['every'], callback=redraw)
            dpg.add_text("Paper")
            dpg.add_combo(list(PAPERS), label="Paper", default_value="12 x 18 in", width=110, tag=u['paper'], callback=redraw)
            dpg.add_combo(["Landscape", "Portrait"], label="Orientation", default_value="Landscape", width=110, tag=u['orient'], callback=redraw)
            dpg.add_input_float(label="Margin (mm)", default_value=20.0, width=100, format="%.1f", tag=u['margin'], callback=redraw)
            dpg.add_input_float(label="Pen Width (mm)", default_value=0.35, width=100, format="%.2f", tag=u['pen'], callback=redraw)
            dpg.add_text("Crop & size (type, then Enter)")
            frac = dict(width=100, format="%.2f", step=0.05, min_value=0.0, max_value=1.0, min_clamped=True,
                        max_clamped=True, on_enter=True, callback=redraw)
            dpg.add_input_float(label="Crop Left (X)", default_value=0.0, tag=u['crop_l'], **frac)
            dpg.add_input_float(label="Crop Top (Y)", default_value=0.0, tag=u['crop_t'], **frac)
            dpg.add_input_float(label="Crop Width", default_value=1.0, tag=u['crop_w'], **frac)
            dpg.add_input_float(label="Crop Height", default_value=1.0, tag=u['crop_h'], **frac)
            dpg.add_input_float(label="Drawing Size (%)", default_value=100.0, width=100, format="%.0f", step=5.0,
                                min_value=5.0, max_value=100.0, min_clamped=True, max_clamped=True, on_enter=True,
                                tag=u['size'], callback=redraw)
            dpg.add_text("Keeping the pen down")
            dpg.add_input_float(label="Skip Outlines Under (mm)", default_value=8.0, width=100, format="%.1f", tag=u['min_len'], callback=redraw)
            dpg.add_input_float(label="Bridge Gaps Up To (mm)", default_value=3.0, width=100, format="%.1f", tag=u['bridge'])
            dpg.add_checkbox(label="Draw Border", default_value=True, tag=u['border'], callback=redraw)
            dpg.add_checkbox(label="Ride Around Border", default_value=True, tag=u['ride'])
            dpg.add_text("Machine")
            dpg.add_input_float(label="Draw Z (mm)", default_value=-0.5, width=100, format="%.2f", tag=u['z_down'])
            dpg.add_input_float(label="Lift Z (mm)", default_value=0.5, width=100, format="%.2f", tag=u['z_up'])
            dpg.add_input_float(label="Draw Feed (mm/min)", default_value=3000.0, width=100, format="%.0f", tag=u['feed'])
            dpg.add_input_float(label="Ride Feed (mm/min)", default_value=6000.0, width=100, format="%.0f", tag=u['ride_feed'])
            dpg.add_input_float(label="Z Feed (mm/min)", default_value=500.0, width=100, format="%.0f", tag=u['z_feed'])
            dpg.add_checkbox(label="Save at End of Batch", default_value=True, tag=u['autosave'])
            with dpg.group(horizontal=True):
                dpg.add_button(label="Plan & Save Now", callback=lambda s=None, d=None: self.plan_and_save())
                dpg.add_button(label="Clear Frames", callback=lambda s=None, d=None: self.reset())
            dpg.add_text("No frames yet. Run a batch.", tag=u['status'], wrap=260)

        self.add_batch_reset_control()
        self.add_bypass_control()
        with dpg.node_attribute(tag=self.output_id, attribute_type=dpg.mvNode_Attr_Output):
            dpg.add_text("Paper Preview")

        self._frames = {}          # frame index -> raw outlines (work px), traced at the threshold used then
        self._frame_thresh = {}    # frame index -> (threshold, bright) those outlines were traced with
        self._raw = {}             # frame index -> full-size grey copy, so threshold / crop can change without rerunning
        self._raw_bytes = 0
        self._shape = None         # (h, w) of the kept frames
        self._work = None          # tracing size for the current crop
        self._est_frames = {}      # frame index -> (outlines, ink mm) as drawn in the preview
        self._missing = 0          # frames in range that can't be re-traced (not kept)
        self._preview = None
        self._dirty = True
        self._last_output = None
        self._session_getter = None

    # ── settings ──
    def cfg(self):
        v = lambda k: dpg.get_value(self.ui[k])
        w, h = PAPERS.get(v('paper') or "12 x 18 in", PAPERS["12 x 18 in"])
        if (v('orient') or "Landscape") == "Landscape":
            w, h = max(w, h), min(w, h)
        else:
            w, h = min(w, h), max(w, h)
        f = lambda k, d: float(v(k)) if v(k) is not None else d
        crop = (f('crop_l', 0.0), f('crop_t', 0.0), f('crop_w', 1.0), f('crop_h', 1.0))
        crop = FULL if crop == FULL else tuple(round(x, 4) for x in crop)
        return dict(name=(v('name') or 'pen_plot').strip() or 'pen_plot', threshold=f('thresh', 0.5), bright=bool(v('bright')),
                    crop=crop, size=min(max(f('size', 100.0), 1.0), 100.0),
                    start=int(v('from') or 0), end=int(v('to') if v('to') is not None else -1), every=max(1, int(v('every') or 1)),
                    paper_w=w, paper_h=h, margin=f('margin', 20.0), pen=f('pen', 0.35), min_len=f('min_len', 8.0),
                    bridge=f('bridge', 3.0), border=bool(v('border')), ride_border=bool(v('ride')),
                    z_down=f('z_down', -0.5), z_up=f('z_up', 0.5), feed=f('feed', 3000.0), ride_feed=f('ride_feed', 6000.0),
                    z_feed=f('z_feed', 500.0), autosave=bool(v('autosave')))

    def _in_range(self, fi, c):
        return fi >= c['start'] and (c['end'] < 0 or fi <= c['end']) and (fi - c['start']) % c['every'] == 0

    def _selected(self, c):
        return [fi for fi in sorted(self._frames) if self._in_range(fi, c)]

    @staticmethod
    def _key(c):
        return (c['threshold'], c['bright'], tuple(c['crop']))

    def _outlines(self, fi, c):
        """Outlines for a stored frame at the current threshold and crop, re-traced from the kept copy if those
        changed. None if the frame was traced differently and its copy wasn't kept."""
        if self._frame_thresh.get(fi) != self._key(c):
            if fi not in self._raw:
                return None
            self._frames[fi], _ = frame_outlines(self._raw[fi], c['threshold'], c['bright'], c['crop'])
            self._frame_thresh[fi] = self._key(c)
        return self._frames[fi]

    def _mark_dirty(self):
        self._dirty = True
        try:
            import __main__
            if hasattr(__main__, 'smart_refresh'):
                __main__.smart_refresh()
        except Exception:
            pass

    # ── lifecycle ──
    def reset(self, sender=None, data=None):
        self._frames, self._frame_thresh, self._raw, self._est_frames = {}, {}, {}, {}
        self._raw_bytes = 0; self._shape = None; self._missing = 0
        self._work = None; self._preview = None; self._dirty = True; self._last_output = None
        self._status("Cleared. Run a batch to collect frames.")

    def _status(self, text):
        try:
            dpg.set_value(self.ui['status'], text)
        except Exception:
            pass

    def _summary(self, c, last=None):
        sel = self._selected(c)
        out = [f"Frames stored: {len(self._frames)}  (plotting {len(sel)})" + (f"   last: {last}" if last is not None else "")]
        if self._work is not None:
            sh = Sheet(self._work, c)
            dw, dh = sh.ww * sh.s, sh.wh * sh.s
            out.append(f"Drawing {dw:.0f} x {dh:.0f} mm ({dw / 25.4:.1f} x {dh / 25.4:.1f} in)")
            n = sum(self._est_frames.get(fi, (0, 0.0))[0] for fi in sel)
            mm = sum(self._est_frames.get(fi, (0, 0.0))[1] for fi in sel)
            out.append(f"{n:,} outlines, ink about {mm / 1000:,.0f} m, pen-down {mm / max(c['feed'], 1) / 60:.1f} h (plus moves)")
            if self._preview is not None:          # how much of the drawing the preview has inked
                ppm = self._preview.shape[1] / c['paper_w']
                b = sh.border()
                x0, x1 = int(b[0, 0] * ppm) + 2, int(b[1, 0] * ppm) - 2
                y0, y1 = int((c['paper_h'] - b[2, 1]) * ppm) + 2, int((c['paper_h'] - b[0, 1]) * ppm) - 2
                box = self._preview[max(y0, 0):y1, max(x0, 0):x1, 0]
                if box.size:
                    cover = float((box < 0.5).mean())
                    out.append(f"Ink covers {cover:.0%} of the drawing" +
                               (": mostly black (fewer frames or a bigger size thins it)" if cover > 0.45 else ""))
        if self._missing:
            out.append(f"{self._missing} frames weren't kept, so they're left out: run the batch again")
        return "\n".join(out)

    def process(self, input_image):
        if input_image is None:
            return self._preview
        if self.is_bypassed():
            return input_image
        c = self.cfg()
        if BaseNode._advancing:
            fi = int(BaseNode._current_frame or 0)
            g = np.clip(input_image, 0, 1).astype(np.float32)
            g = g.mean(axis=2) if g.ndim == 3 else g
            h, w = g.shape[:2]; rw = min(RAW_W, w)
            if rw != w:
                g = cv2.resize(g, (rw, max(1, round(h * rw / w))), interpolation=cv2.INTER_AREA)
            keep = (g * 255).round().astype(np.uint8)
            if self._shape is not None and self._shape != keep.shape:
                print(f"  Pen Path: frame size changed {self._shape[::-1]} -> {keep.shape[::-1]}, starting over")
                self.reset()
            self._shape = keep.shape
            self._work = work_size(keep.shape[1], keep.shape[0], c['crop'])
            self._frames[fi], _ = frame_outlines(keep, c['threshold'], c['bright'], c['crop'])
            self._frame_thresh[fi] = self._key(c)
            if fi in self._raw or self._raw_bytes + keep.nbytes <= RAW_BUDGET:
                if fi not in self._raw:
                    self._raw_bytes += keep.nbytes
                self._raw[fi] = keep
            if self._in_range(fi, c) and self._preview is not None and not self._dirty:
                self._draw_frame(self._preview, fi, self._frames[fi], c)
            self._status(self._summary(c, last=fi))
        if self._dirty or self._preview is None:
            self._render_preview(c)
        self._last_output = self._preview
        return self._preview

    # ── preview ──
    def _preview_canvas(self, c):
        ppm = 900.0 / c['paper_w']
        img = np.ones((int(c['paper_h'] * ppm), int(c['paper_w'] * ppm), 3), np.float32)
        return img, ppm

    def _draw_frame(self, img, fi, outlines, c):
        if self._work is None:
            return
        sh = Sheet(self._work, c); ppm = img.shape[1] / c['paper_w']; wpx = max(1, round(c['pen'] * ppm))
        n, mm = 0, 0.0
        for o in outlines:
            p = sh.to_paper(o)
            ln = poly_len(np.vstack([p, p[:1]]))
            if ln < c['min_len']:
                continue
            n += 1; mm += ln
            q = np.column_stack([p[:, 0] * ppm, (c['paper_h'] - p[:, 1]) * ppm]).round().astype(np.int32)
            cv2.polylines(img, [q], True, (0.1, 0.1, 0.1), wpx, cv2.LINE_AA)
        self._est_frames[fi] = (n, mm)

    def _render_preview(self, c):
        img, ppm = self._preview_canvas(c)
        self._est_frames = {}; self._missing = 0
        if self._shape is not None:
            self._work = work_size(self._shape[1], self._shape[0], c['crop'])
            sh = Sheet(self._work, c)
            if c['border']:
                b = sh.border()
                q = np.column_stack([b[:, 0] * ppm, (c['paper_h'] - b[:, 1]) * ppm]).round().astype(np.int32)
                cv2.polylines(img, [q], False, (0.1, 0.1, 0.1), max(1, round(c['pen'] * ppm)), cv2.LINE_AA)
            for fi in self._selected(c):
                o = self._outlines(fi, c)
                if o is None:
                    self._missing += 1
                    continue
                self._draw_frame(img, fi, o, c)
        self._preview = img
        self._dirty = False
        if self._shape is not None:
            self._status(self._summary(c))

    # ── plan + save ──
    def plan_and_save(self, sender=None, data=None):
        c = self.cfg()
        sel = self._selected(c)
        if not sel or self._shape is None:
            self._status("Nothing to plot yet: run a batch first (and check From / To).")
            return None
        self._work = work_size(self._shape[1], self._shape[0], c['crop'])
        used, frames = [], []
        for fi in sel:
            o = self._outlines(fi, c)
            if o is not None:
                used.append(fi); frames.append(o)
        if not used:
            self._status("These frames weren't kept at this crop / threshold: run the batch again.")
            return None
        self._status(f"Planning {len(used)} frames…")
        print(f"--- Pen Path: planning {len(used)} frames ---")
        moves, st = plan(frames, self._work, c)
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        folder = os.path.join(base, "output_data", "plots", f"{c['name']}_{int(time.time())}")
        write_plot(folder, c['name'], moves, st, c)
        if self._session_getter is not None:
            try:
                from ..session import SessionManager
                ns, lnks = self._session_getter()
                SessionManager().save_session(os.path.join(folder, "workspace.json"), ns, lnks)
            except Exception as ex:
                print(f"  Pen Path: could not save workspace: {ex}")
        mb = os.path.getsize(os.path.join(folder, f"{c['name']}.gcode")) / 1e6
        dw, dh = st['drawing_mm']
        msg = (f"Saved {len(used)} frames (from {used[0]} to {used[-1]})\n{st['outlines']:,} outlines, {st['lifts']:,} lifts, "
               f"about {st['hours']} h\nDrawing {dw:.0f} x {dh:.0f} mm, G-code {mb:.1f} MB\n→ output_data/plots/{os.path.basename(folder)}")
        self._status(msg); print("  " + msg.replace("\n", "\n  "))
        return folder
