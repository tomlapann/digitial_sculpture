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

Erase mode (Tom's idea, 2026-12-11): each frame, the INSIDE of the black (mark) area erases older lines and only
its EDGE is a line. Paper can't erase, so the node works the final drawing out first, newest frame back to oldest:
an outline survives only where no later frame's inside covers it. Lines that repeat an existing line (within
"Merge Repeats Within") are drawn once. Plotting newest-first means an older line is cut exactly where a later line
already is, so the pen can ride along that ink to the next piece instead of lifting. The Paper Preview shows the
exact drawing (during a batch it paints forward, like the screen: insides go white, edges go black).

Time: the estimate follows how GRBL really moves (slowing at every corner, accelerating on short segments),
using Machine Accel and Corner Tolerance ($120 and $11 on the controller), so it is close to the clock.

Plot Station: tick "Send to Station After Saving" and the G-code goes straight into the station's file list
(and is loaded, ready to Run). Address and PIN are kept in output_data/plot_station.json, not in workspaces.

Saves to output_data/plots/<name>_<time>/: <name>.gcode (X0 Y0 = paper lower-left, Z0 = pen touching
the paper, no spindle commands), <name>.svg, paper preview, route map (blue = riding on ink, red = bridges,
green = lifts) and plan.json with the settings and numbers.
"""
import os
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request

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
RAPID_XY, RAPID_Z, ACCEL_Z = 8000.0, 500.0, 50.0     # controller max rates (mm/min) and Z accel (mm/s^2)
LOOKAHEAD = 15         # GRBL plans this many moves ahead: it must be able to stop within them
STUDIO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATION_FILE = os.path.join(STUDIO, "output_data", "plot_station.json")
STATION_DEFAULT = dict(address="plotstation.local:8765", pin="", send=False, load=True)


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


# ─── erase mode ────────────────────────────────────────────────────────────────

def frame_mask(img, threshold, bright, crop=FULL):
    """Mark mask (uint8 0/1) at tracing size: the same pixels frame_outlines draws around."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    g = g.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    ww, wh = work_size(g.shape[1], g.shape[0], crop)
    if tuple(crop) != FULL:
        x0, y0, x1, y1 = crop_box(g.shape[1], g.shape[0], crop)
        g = g[y0:y1, x0:x1]
    h, w = g.shape[:2]
    if (ww, wh) != (w, h):
        g = cv2.resize(g, (ww, wh), interpolation=cv2.INTER_AREA if ww < w else cv2.INTER_LINEAR)
    return ((g > threshold) if bright else (g < threshold)).astype(np.uint8)


def _runs(c, keep):
    """Split closed contour c (Nx2) into the runs where keep is True (a fully kept contour stays closed)."""
    if keep.all():
        return [np.vstack([c, c[:1]])]
    if not keep.any():
        return []
    start = int(np.argmin(keep))
    c, k = np.roll(c, -start, axis=0), np.roll(keep, -start)
    out, cur = [], []
    for p, ok in zip(c, k):
        if ok:
            cur.append(p)
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return out


def erase_strokes(masks, cfg, mm_per_px):
    """masks: [(frame, mask)] in time order. Returns [(frame, [open polylines, work px float32])] in draw order.
    A frame's edge survives where no LATER frame's inside covers it; repeats of a later line are dropped."""
    if not masks:
        return []
    cover = ink = None
    m = max(0, int(cfg['er_margin']))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
    near_px = max(0, int(cfg['er_merge']))
    near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near_px + 1, 2 * near_px + 1)) if near_px else None
    pen_px = max(1, int(round(cfg['pen'] / max(mm_per_px, 1e-6))))
    gap = int(round(cfg['er_gap'] / max(mm_per_px, 1e-6)))
    min_px = cfg['er_min'] / max(mm_per_px, 1e-6)
    out = []
    for fi, mask in reversed(masks):
        mask = mask() if callable(mask) else mask
        if cover is None:
            cover = np.zeros(mask.shape, np.uint8); ink = np.zeros(mask.shape, np.uint8)
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        near = cv2.dilate(ink, near_k) if near_k is not None else None
        mine = []
        for c in cs:
            c = c.reshape(-1, 2)
            if len(c) < 3:
                continue
            xs, ys = c[:, 0], c[:, 1]
            free = cover[ys, xs] == 0
            keep = free & (near[ys, xs] == 0) if near is not None else free.copy()
            if gap > 0 and keep.any() and not keep.all() and len(keep) > 2 * gap:
                k2 = np.concatenate([keep[-gap:], keep, keep[:gap]]).astype(np.uint8).reshape(1, -1)
                k2 = cv2.morphologyEx(k2, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)).ravel()[gap:-gap].astype(bool)
                keep = k2 & free                      # fill short merge gaps, never across an erased part
            for r in _runs(c, keep):
                if poly_len(r.astype(np.float32)) >= min_px:
                    mine.append(cv2.approxPolyDP(r.reshape(-1, 1, 2).astype(np.float32), 0.6, False).reshape(-1, 2))
        for r in mine:
            cv2.polylines(ink, [r.reshape(-1, 1, 2).round().astype(np.int32)], False, 1, pen_px)
        out.append((fi, mine))
        if m:
            cover |= cv2.erode(mask, kern)
        else:
            cover |= mask
    return out if cfg.get('newest_first', True) else out[::-1]


# ─── time (how GRBL really moves) ──────────────────────────────────────────────

def chain_seconds(pts, feeds, acc, jdev):
    """Seconds for one pen-down chain (paper mm, Nx2) starting and ending at rest. feeds: mm/min per segment
    (or one number). Junction speeds from the corner tolerance, look-ahead limit, accel/decel on every segment."""
    d = np.diff(np.asarray(pts, np.float64), axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    f = np.broadcast_to(np.asarray(feeds, np.float64), L.shape)
    ok = L > 1e-6
    d, L, f = d[ok], L[ok], f[ok]
    n = len(L)
    if n == 0:
        return 0.0
    u = d / L[:, None]
    a = acc / np.maximum(np.abs(u).max(axis=1), 1e-9)
    v = np.minimum(f, RAPID_XY) / 60.0
    vj = np.zeros(n + 1)
    if n > 1:
        cos = -(u[:-1] * u[1:]).sum(axis=1)
        sd2 = np.sqrt(np.clip(0.5 * (1.0 - cos), 0.0, 1.0))
        with np.errstate(divide='ignore', invalid='ignore'):
            v2 = np.where(sd2 < 0.999999, a[1:] * jdev * sd2 / (1.0 - sd2), 1e12)
        v2 = np.where(cos > 0.999999, 0.0, v2)
        vj[1:n] = np.sqrt(np.minimum(np.minimum(v2, v[:-1] ** 2), v[1:] ** 2))
    cs = np.concatenate([[0.0], np.cumsum(L)])
    ahead = cs[np.minimum(np.arange(n) + LOOKAHEAD, n)] - cs[:n]
    vj[:n] = np.minimum(vj[:n], np.sqrt(2 * a * ahead))
    vl, al, Ll = vj.tolist(), a.tolist(), L.tolist()
    for i in range(n - 1, -1, -1):
        x = math.sqrt(vl[i + 1] ** 2 + 2 * al[i] * Ll[i])
        if x < vl[i]:
            vl[i] = x
    for i in range(n):
        x = math.sqrt(vl[i] ** 2 + 2 * al[i] * Ll[i])
        if x < vl[i + 1]:
            vl[i + 1] = x
    vj = np.array(vl)
    v0, v1 = vj[:-1], vj[1:]
    da, dd = (v * v - v0 * v0) / (2 * a), (v * v - v1 * v1) / (2 * a)
    cruise = da + dd <= L
    t_c = (v - v0) / a + (v - v1) / a + (L - da - dd) / v
    vp = np.sqrt(np.maximum((2 * a * L + v0 * v0 + v1 * v1) / 2, 0.0))
    t_t = (vp - v0) / a + (vp - v1) / a
    return float(np.where(cruise, t_c, t_t).sum())


def _straight_seconds(dist, vmax_mm_min, acc):
    v = vmax_mm_min / 60.0
    if dist <= 0:
        return 0.0
    return dist / v + v / acc if dist >= v * v / acc else 2 * math.sqrt(dist / acc)


def estimate_seconds(moves, cfg):
    """Clock time for a planned drawing: pen-down chains with corner slow-downs, plus lifts and rapid moves."""
    acc, jdev = cfg.get('accel', 500.0), cfg.get('jdev', 0.02)
    dz = abs(cfg['z_up'] - cfg['z_down'])
    t, chain, feeds = 0.0, [], []

    def flush():
        nonlocal t, chain, feeds
        if len(chain) > 1:
            t += chain_seconds(np.array(chain), np.array(feeds), acc, jdev)
        chain, feeds = [], []

    for kind, pts in moves:
        if kind == 'lift':
            flush()
            t += _straight_seconds(dz, RAPID_Z, ACCEL_Z) + _straight_seconds(dz, min(cfg['z_feed'], RAPID_Z), ACCEL_Z)
            t += _straight_seconds(poly_len(pts), RAPID_XY, acc)
            continue
        f = cfg['ride_feed'] if kind == 'retrace' else cfg['feed']
        if not chain:
            chain.append(pts[0])
        elif not np.allclose(chain[-1], pts[0]):
            chain.append(pts[0]); feeds.append(f)
        for q in pts[1:]:
            chain.append(q); feeds.append(f)
    flush()
    return t


# ─── Plot Station ──────────────────────────────────────────────────────────────

def station_settings():
    try:
        with open(STATION_FILE) as fh:
            return {**STATION_DEFAULT, **json.load(fh)}
    except (OSError, ValueError):
        return dict(STATION_DEFAULT)


def save_station_settings(d):
    try:
        os.makedirs(os.path.dirname(STATION_FILE), exist_ok=True)
        with open(STATION_FILE, 'w') as fh:
            json.dump({k: d.get(k, STATION_DEFAULT[k]) for k in STATION_DEFAULT}, fh, indent=1)
    except OSError as ex:
        print(f"  Pen Path: could not save station settings: {ex}")


def send_to_station(gcode_path, st):
    """Upload a G-code file into the Plot Station's library, and load it there if st['load']. Returns a message."""
    addr = (st.get('address') or '').strip().rstrip('/')
    if not addr:
        return "No station address set."
    if not addr.startswith('http'):
        addr = 'http://' + addr
    name = os.path.basename(gcode_path)
    head = {'X-Pin': st.get('pin') or '', 'Content-Type': 'application/octet-stream'}
    try:
        with open(gcode_path, 'rb') as fh:
            req = urllib.request.Request(f"{addr}/api/files/upload?name={urllib.parse.quote(name)}", data=fh.read(),
                                         method='POST', headers=head)
        with urllib.request.urlopen(req, timeout=30) as r:
            up = json.loads(r.read())
        msg = f"Sent to the station as {up['name']}"
        if st.get('load', True):
            req = urllib.request.Request(f"{addr}/api/files/load", data=json.dumps({'path': up['path']}).encode(),
                                         method='POST', headers={'X-Pin': head['X-Pin'], 'Content-Type': 'application/json'})
            try:
                with urllib.request.urlopen(req, timeout=30):
                    msg += ", loaded and ready to Run"
            except urllib.error.HTTPError as e:
                why = json.loads(e.read() or b'{}').get('error', e.reason)
                msg += f" (in its Files list; not loaded: {why})"
        return msg + "."
    except urllib.error.HTTPError as e:
        return "The station wants the right PIN." if e.code == 401 else f"The station refused it ({e.code})."
    except (urllib.error.URLError, OSError) as e:
        return f"Couldn't reach the station at {addr} ({getattr(e, 'reason', e)}). Is it on, and on the same Wi-Fi?"


# ─── planning ──────────────────────────────────────────────────────────────────

def plan(frames, work_size, cfg, log=print, open_paths=False):
    """frames: list (draw order) of outline lists. Returns (moves, stats); moves = [(kind, Nx2 mm)],
    kind in draw | retrace | bridge | lift. open_paths: pieces with two ends (erase mode) instead of closed loops."""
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
        if open_paths:
            loops = [p for p in (sh.to_paper(o) for o in outlines) if len(p) > 1 and poly_len(p) >= min_len]
            ends = lambda i: loops[i][[0, -1]]
        else:
            loops = [p for p in (sh.to_paper(o) for o in outlines) if poly_len(np.vstack([p, p[:1]])) >= min_len]
            ends = lambda i: loops[i]
        left = list(range(len(loops)))
        if open_paths and loops:
            E = np.stack([np.stack([lp[0], lp[-1]]) for lp in loops])          # (n, 2 ends, xy)
            done = np.zeros(len(loops), bool)
        while left:
            if open_paths:
                dd = np.hypot(E[:, :, 0] - pos[0], E[:, :, 1] - pos[1]); dmin = np.where(done, np.inf, dd.min(axis=1))
                near = [int(i) for i in np.argsort(dmin)[:6] if not done[i]]
                dists = {i: dd[i] for i in near}
            else:
                dists = {i: np.hypot(*(ends(i) - pos).T) for i in left}
                near = sorted(left, key=lambda i: dists[i].min())[:6]
            best = None
            for n_try, i in enumerate(near):
                j = int(np.argmin(dists[i])); d = float(dists[i][j])
                if open_paths:
                    j = 0 if j == 0 else len(loops[i]) - 1
                Q = loops[i][j]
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
            if open_paths:
                L = loops[i] if j == 0 else loops[i][::-1]
            else:
                L = np.vstack([loops[i][j:], loops[i][:j + 1]])
            moves.append(('draw', L)); stamp(L)
            st['outlines'] += 1; st['draw_mm'] += poly_len(L); pos = L[-1]; left.remove(i)
            if open_paths:
                done[i] = True
        if fi % 10 == 0:
            log(f"  Pen Path: frame {fi + 1}/{len(frames)}, lifts so far {st['lifts']}, {time.time() - t0:.0f}s")
    lift_s = 2 * abs(cfg['z_up'] - cfg['z_down']) / max(cfg['z_feed'], 1) * 60
    minutes = ((st['draw_mm'] + st['bridge_mm']) / max(cfg['feed'], 1) + st['ride_mm'] / max(cfg['ride_feed'], 1)
               + st['lift_mm'] / 4000 + st['lifts'] * lift_s / 60)
    secs = estimate_seconds(moves, cfg)
    st.update(frames=len(frames), hours=round(secs / 3600, 2), hours_without_corners=round(minutes / 60, 2),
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
               'min_len', 'bridge', 'border', 'ride', 'z_down', 'z_up', 'feed', 'ride_feed', 'z_feed', 'autosave', 'status',
               'erase', 'er_margin', 'er_merge', 'er_gap', 'er_min', 'newest', 'er_order', 'er_bridge', 'accel', 'jdev',
               'st_send', 'st_load', 'st_addr', 'st_pin']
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
            dpg.add_text("Erase mode (inside erases, edge draws)")
            dpg.add_checkbox(label="Erase Mode", default_value=False, tag=u['erase'], callback=redraw)
            ent = dict(width=100, on_enter=True, callback=redraw)
            dpg.add_input_int(label="Erase Margin (px)", default_value=1, min_value=0, min_clamped=True, tag=u['er_margin'], **ent)
            dpg.add_input_int(label="Merge Repeats Within (px)", default_value=1, min_value=0, min_clamped=True, tag=u['er_merge'], **ent)
            dpg.add_input_float(label="Fill Gaps Under (mm)", default_value=1.0, format="%.1f", min_value=0.0, min_clamped=True, tag=u['er_gap'], **ent)
            dpg.add_input_float(label="Skip Pieces Under (mm)", default_value=2.0, format="%.1f", min_value=0.0, min_clamped=True, tag=u['er_min'], **ent)
            dpg.add_checkbox(label="Draw Newest First", default_value=True, tag=u['newest'], callback=redraw)
            dpg.add_input_float(label="Erase Bridge Gaps Up To (mm)", default_value=0.5, format="%.2f", min_value=0.0, min_clamped=True, tag=u['er_bridge'], width=100)
            dpg.add_combo(["Nearest Piece (fewest lifts)", "Frame by Frame"], label="Erase Draw Order",
                          default_value="Nearest Piece (fewest lifts)", width=170, tag=u['er_order'])
            dpg.add_text("Machine")
            dpg.add_input_float(label="Draw Z (mm)", default_value=-0.5, width=100, format="%.2f", tag=u['z_down'])
            dpg.add_input_float(label="Lift Z (mm)", default_value=0.5, width=100, format="%.2f", tag=u['z_up'])
            dpg.add_input_float(label="Draw Feed (mm/min)", default_value=3000.0, width=100, format="%.0f", tag=u['feed'])
            dpg.add_input_float(label="Ride Feed (mm/min)", default_value=6000.0, width=100, format="%.0f", tag=u['ride_feed'])
            dpg.add_input_float(label="Z Feed (mm/min)", default_value=500.0, width=100, format="%.0f", tag=u['z_feed'])
            dpg.add_input_float(label="Machine Accel (mm/s2)", default_value=500.0, width=100, format="%.0f", tag=u['accel'], on_enter=True, callback=redraw)
            dpg.add_input_float(label="Corner Tolerance (mm)", default_value=0.02, width=100, format="%.3f", tag=u['jdev'], on_enter=True, callback=redraw)
            dpg.add_checkbox(label="Save at End of Batch", default_value=True, tag=u['autosave'])
            st = station_settings()
            keep_station = lambda s=None, d=None: self._save_station()
            dpg.add_text("Plot Station")
            dpg.add_checkbox(label="Send to Station After Saving", default_value=st['send'], tag=u['st_send'], callback=keep_station)
            dpg.add_checkbox(label="Load It There, Ready to Run", default_value=st['load'], tag=u['st_load'], callback=keep_station)
            dpg.add_input_text(label="", default_value=st['address'], width=150, tag=u['st_addr'], callback=keep_station)   # no label: kept out of workspaces
            with dpg.group(horizontal=True):
                dpg.add_input_text(label="", default_value=st['pin'], password=True, width=60, tag=u['st_pin'], callback=keep_station)
                dpg.add_text("Station address / PIN")
            dpg.add_button(label="Send Last Plot to Station", callback=lambda s=None, d=None: self._send_last())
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
        self._erase_cache = None   # (key, strokes) for erase mode
        self._was_live = False     # painted forward during a batch (erase mode): redraw exactly afterwards
        self._last_gcode = None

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
                    z_feed=f('z_feed', 500.0), autosave=bool(v('autosave')),
                    erase=bool(v('erase')), er_margin=int(v('er_margin') or 0), er_merge=int(v('er_merge') or 0),
                    er_gap=f('er_gap', 1.0), er_min=f('er_min', 2.0), newest_first=bool(v('newest')) if v('newest') is not None else True,
                    er_order='frames' if (v('er_order') or '').startswith('Frame') else 'nearest',
                    er_bridge=f('er_bridge', 0.5),
                    accel=f('accel', 500.0) or 500.0, jdev=f('jdev', 0.02) or 0.02)

    def _station(self):
        v = lambda k: dpg.get_value(self.ui[k])
        return dict(address=v('st_addr') or '', pin=v('st_pin') or '', send=bool(v('st_send')), load=bool(v('st_load')))

    def _save_station(self):
        save_station_settings(self._station())

    def _send_last(self):
        if not self._last_gcode or not os.path.isfile(self._last_gcode):
            self._status("Nothing saved yet this session: press Plan & Save Now first.")
            return
        self._status(f"Sending {os.path.basename(self._last_gcode)} to the station…")
        msg = send_to_station(self._last_gcode, self._station())
        self._status(msg); print("  Pen Path: " + msg)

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

    def _erase_result(self, c):
        """Erase-mode drawing for the selected frames: [(frame, [open polylines in work px])] in draw order."""
        sel = self._selected(c)
        kept = [fi for fi in sel if fi in self._raw]
        self._missing = len(sel) - len(kept)
        key = (tuple(kept), self._key(c), c['er_margin'], c['er_merge'], c['er_gap'], c['er_min'], c['newest_first'],
               c['pen'], c['size'], c['paper_w'], c['paper_h'], c['margin'])
        if self._erase_cache is not None and self._erase_cache[0] == key:
            return self._erase_cache[1]
        sh = Sheet(self._work, c)
        masks = [(fi, (lambda fi=fi: frame_mask(self._raw[fi], c['threshold'], c['bright'], c['crop']))) for fi in kept]
        t0 = time.time()
        strokes = erase_strokes(masks, c, sh.s)
        print(f"  Pen Path: erase mode worked out {len(kept)} frames in {time.time() - t0:.1f}s")
        self._erase_cache = (key, strokes)
        return strokes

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
            n = sum(self._est_frames.get(fi, (0, 0.0, 0.0))[0] for fi in sel)
            mm = sum(self._est_frames.get(fi, (0, 0.0, 0.0))[1] for fi in sel)
            secs = sum(self._est_frames.get(fi, (0, 0.0, 0.0))[2] for fi in sel)
            what = "pieces" if c['erase'] else "outlines"
            out.append(f"{n:,} {what}, ink about {mm / 1000:,.1f} m, drawing about {secs / 3600:.1f} h with corner slow-downs (plus moves; Plan gives the total)")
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
                if c['erase']:
                    self._paint_live(self._preview, keep, self._frames[fi], c); self._was_live = True
                else:
                    self._draw_frame(self._preview, fi, self._frames[fi], c)
            self._status(self._summary(c, last=fi) if not c['erase'] else
                         f"Erase mode: painting frame {fi} live. The exact drawing and numbers appear when the batch ends.")
        elif self._was_live:
            self._was_live = False; self._dirty = True; self._erase_cache = None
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
        n, mm, secs = 0, 0.0, 0.0
        for o in outlines:
            p = sh.to_paper(o)
            pc = np.vstack([p, p[:1]])
            ln = poly_len(pc)
            if ln < c['min_len']:
                continue
            n += 1; mm += ln; secs += chain_seconds(pc, c['feed'], c['accel'], c['jdev'])
            q = np.column_stack([p[:, 0] * ppm, (c['paper_h'] - p[:, 1]) * ppm]).round().astype(np.int32)
            cv2.polylines(img, [q], True, (0.1, 0.1, 0.1), wpx, cv2.LINE_AA)
        self._est_frames[fi] = (n, mm, secs)

    def _paint_live(self, img, keep, outlines, c):
        """Erase mode during a batch: the inside of this frame's marks goes back to paper, then its edges are drawn."""
        if self._work is None:
            return
        sh = Sheet(self._work, c); ppm = img.shape[1] / c['paper_w']
        mask = frame_mask(keep, c['threshold'], c['bright'], c['crop'])
        m = max(0, int(c['er_margin']))
        inside = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))) if m else mask
        x0, y0 = int(round(sh.ox * ppm)), int(round((c['paper_h'] - sh.oy - sh.wh * sh.s) * ppm))
        bw, bh = max(1, int(round(sh.ww * sh.s * ppm))), max(1, int(round(sh.wh * sh.s * ppm)))
        small = cv2.resize(inside, (bw, bh), interpolation=cv2.INTER_NEAREST).astype(bool)
        region = img[y0:y0 + bh, x0:x0 + bw]
        region[small[:region.shape[0], :region.shape[1]]] = 1.0
        wpx = max(1, round(c['pen'] * ppm))
        for o in outlines:
            p = sh.to_paper(o)
            q = np.column_stack([p[:, 0] * ppm, (c['paper_h'] - p[:, 1]) * ppm]).round().astype(np.int32)
            cv2.polylines(img, [q], True, (0.1, 0.1, 0.1), wpx, cv2.LINE_AA)

    def _draw_erase(self, img, c):
        sh = Sheet(self._work, c); ppm = img.shape[1] / c['paper_w']; wpx = max(1, round(c['pen'] * ppm))
        for fi, pieces in self._erase_result(c):
            n, mm, secs = 0, 0.0, 0.0
            for r in pieces:
                p = sh.to_paper(r)
                n += 1; mm += poly_len(p); secs += chain_seconds(p, c['feed'], c['accel'], c['jdev'])
                q = np.column_stack([p[:, 0] * ppm, (c['paper_h'] - p[:, 1]) * ppm]).round().astype(np.int32)
                cv2.polylines(img, [q], False, (0.1, 0.1, 0.1), wpx, cv2.LINE_AA)
            self._est_frames[fi] = (n, mm, secs)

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
            if c['erase']:
                self._draw_erase(img, c)
            else:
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
        if c['erase']:
            for fi, pieces in self._erase_result(c):
                used.append(fi); frames.append(pieces)
            used.sort()
        else:
            for fi in sel:
                o = self._outlines(fi, c)
                if o is not None:
                    used.append(fi); frames.append(o)
        if not used:
            self._status("These frames weren't kept at this crop / threshold: run the batch again.")
            return None
        self._status(f"Planning {len(used)} frames…")
        print(f"--- Pen Path: planning {len(used)} frames{' (erase mode)' if c['erase'] else ''} ---")
        if c['erase']:
            if c['er_order'] == 'nearest':             # the look is already decided; only the path changes
                frames = [[p for grp in frames for p in grp]]
            moves, st = plan(frames, self._work, {**c, 'min_len': c['er_min'], 'bridge': c['er_bridge']}, open_paths=True)
            st['frames'] = len(used)
        else:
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
        gpath = os.path.join(folder, f"{c['name']}.gcode")
        self._last_gcode = gpath
        mb = os.path.getsize(gpath) / 1e6
        dw, dh = st['drawing_mm']
        what = "pieces" if c['erase'] else "outlines"
        msg = (f"Saved {len(used)} frames (from {used[0]} to {used[-1]})\n{st['outlines']:,} {what}, {st['lifts']:,} lifts, "
               f"about {st['hours']} h on the machine\nDrawing {dw:.0f} x {dh:.0f} mm, G-code {mb:.1f} MB\n→ output_data/plots/{os.path.basename(folder)}")
        station = self._station()
        if station['send']:
            msg += "\n" + send_to_station(gpath, station)
        self._status(msg); print("  " + msg.replace("\n", "\n  "))
        return folder
