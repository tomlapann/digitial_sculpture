#!/usr/bin/env python3
"""
node_smoke_test.py: builds every processing node with its default settings and feeds it awkward but realistic
images, then reports which nodes crash, return odd results, or are slow. No window opens, nothing is saved.

Run from Digital_Sculpture_Studio/:
    ../.venv/bin/python tools/node_smoke_test.py            (all nodes)
    ../.venv/bin/python tools/node_smoke_test.py Glow Tint  (only nodes whose name contains Glow or Tint)

What each node gets, in order, on ONE node (so accumulators see a "sequence"):
    color          240x320 colour frame (the normal case)
    color again    same size, next frame
    size change    180x260 colour frame (a loader switched files, or a crop changed)
    grey 2-D       240x320 single-channel array (what some nodes output)
    black / white  all 0 / all 1
Multi-input nodes also get: every input connected, only the first connected, and inputs of different sizes.
Output checks: None, not float32, NaN/inf, values outside 0..1, 2-D output (downstream nodes expect 3 channels).
Speed: one 972x1296 frame (the tree size), reported if a call takes longer than 0.3 s.
"""
import inspect, os, sys, time, traceback, warnings
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import dearpygui.dearpygui as dpg
from studio_libs.base import BaseNode
import studio_libs.processors.vision as vision
import studio_libs.processors.compositing as compositing
import studio_libs.processors.math as smath
import studio_libs.processors.geometry as geometry
import studio_libs.processors.classic as classic

SKIP = {"BaseNode", "FloatMathNode"}          # FloatMathNode is unfinished/unused
SLOW_S = 0.3


def test_images():
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = (xx / w); g = (yy / h)
    b = ((np.hypot(xx - w * .5, yy - h * .5) < 60) * 0.9).astype(np.float32)
    color = np.dstack([r, g, b]).astype(np.float32)
    color2 = np.roll(color, 7, axis=1)
    small = np.ascontiguousarray(color[:180, :260])
    grey = color.mean(axis=2).astype(np.float32)
    return [("color", color), ("color again", color2), ("size change", small), ("grey 2-D", grey),
            ("black", np.zeros_like(color)), ("white", np.ones_like(color))]


def check_output(out):
    """Return a list of problems with a node's output (empty = fine)."""
    probs = []
    outs = out if isinstance(out, tuple) else (out,)
    for o in outs:
        if o is None:
            probs.append("returned None"); continue
        if not isinstance(o, np.ndarray):
            continue
        if o.dtype != np.float32:
            probs.append(f"dtype {o.dtype}")
        if o.size and not np.isfinite(o).all():
            probs.append("NaN/inf in output")
        elif o.size and (o.min() < -1e-3 or o.max() > 1.001):
            probs.append(f"values {o.min():.2f}..{o.max():.2f}")
        if o.ndim == 2:
            probs.append("2-D output")
    return probs


def where(exc):
    tb = traceback.extract_tb(exc.__traceback__)
    lib = [f for f in tb if "studio_libs" in f.filename] or tb
    f = lib[-1]
    return f"{os.path.relpath(f.filename, HERE)}:{f.lineno}"


def main(filters):
    dpg.create_context()
    dpg.create_viewport(title="smoke", width=1, height=1)
    with dpg.window(tag="smoke_win"):
        dpg.add_node_editor(tag="main_editor")
    dpg.setup_dearpygui()

    classes = []
    for mod in (vision, compositing, smath, geometry, classic):
        for name, c in vars(mod).items():
            if (inspect.isclass(c) and issubclass(c, BaseNode) and c is not BaseNode and c.__module__ == mod.__name__
                    and name not in SKIP and hasattr(c, "process")):
                classes.append((mod.__name__.split(".")[-1], name, c))
    if filters:
        classes = [x for x in classes if any(f.lower() in x[1].lower() for f in filters)]

    imgs = test_images()
    big = np.dstack([np.tile(np.linspace(0, 1, 1296, dtype=np.float32), (972, 1))] * 3)
    big[300:700, 400:900] = 0.1
    results = []                                       # (node, case, kind, detail, where)
    timings = []
    BaseNode._advancing = True
    for modname, name, cls in classes:
        try:
            node = cls(name, [0, 0])
        except Exception as e:
            results.append((name, "create", "CRASH", f"{type(e).__name__}: {e}", where(e)))
            continue
        params = [p for p in inspect.signature(node.process).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        n_in = len(params)
        cases = []
        if n_in <= 1:
            cases = [(lab, (img,)) for lab, img in imgs]
        else:
            c, c2, small = imgs[0][1], imgs[1][1], imgs[2][1]
            cases = [("all inputs", tuple([c] * n_in)), ("all inputs, next frame", tuple([c2] * n_in)),
                     ("only first input", tuple([c] + [None] * (n_in - 1))),
                     ("inputs of different sizes", tuple([c] + [small] * (n_in - 1))),
                     ("grey 2-D inputs", tuple([imgs[3][1]] * n_in))]
        for lab, args in cases:
            BaseNode._current_frame += 1
            try:
                out = node.process(*args)
                for p in check_output(out):
                    results.append((name, lab, "ODD", p, ""))
            except Exception as e:
                results.append((name, lab, "CRASH", f"{type(e).__name__}: {str(e)[:120]}", where(e)))
        # speed on a tree-sized frame
        try:
            node2 = cls(name, [0, 0])
            args = tuple([big] * max(1, n_in))
            node2.process(*args)
            t = time.time(); node2.process(*args); dt = time.time() - t
            timings.append((dt, name))
        except Exception:
            pass

    dpg.destroy_context()
    crashes = [r for r in results if r[2] == "CRASH"]
    odd = [r for r in results if r[2] == "ODD"]
    print(f"\n{len(classes)} nodes tested. {len({r[0] for r in crashes})} crash on something, "
          f"{len({r[0] for r in odd})} give odd output.\n")
    print("CRASHES")
    for r in crashes:
        print(f"  {r[0]:28s} {r[1]:26s} {r[3]}   [{r[4]}]")
    print("\nODD OUTPUT")
    seen = set()
    for r in odd:
        k = (r[0], r[3])
        if k in seen: continue
        seen.add(k)
        cs = sorted({x[1] for x in odd if x[0] == r[0] and x[3] == r[3]})
        print(f"  {r[0]:28s} {r[3]:22s} on: {', '.join(cs)}")
    print(f"\nSLOW (> {SLOW_S}s on one 972x1296 frame)")
    for dt, name in sorted(timings, reverse=True):
        if dt > SLOW_S:
            print(f"  {name:28s} {dt:.2f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
