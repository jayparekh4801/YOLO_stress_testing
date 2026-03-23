#!/usr/bin/env python3
"""
Goal
----
Patch a directory of YOLO-OBB label files (*.txt) by adding a synthetic DRONE box
when the DRONE box is missing but key parts are detected.

Assumptions
-----------
- The INPUT directory is "independent": it contains only label .txt files.
- Output is written to OUTPUT directory with the same filenames.
- Coordinates are normalized (0..1).
- Each line is either:
    cls cx cy w h [conf]
  or
    cls x1 y1 x2 y2 x3 y3 x4 y4 [conf]
- Output is always written in polygon format:
    cls x1 y1 x2 y2 x3 y3 x4 y4 conf

Hard-coded class IDs (as per your dataset)
------------------------------------------
names:
  0: drone
  1: drone_body
  2: drone_landing_gear
  3: drone_motor

CLI
---
python xai_patch_min2args_2.py /path/to/input_labels /path/to/output_labels
"""

from __future__ import annotations
import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional


# ---------------------------
# Hard-coded class IDs
# ---------------------------
DRONE_ID   = 0
BODY_ID    = 1
LANDING_ID = 2
MOTOR_ID   = 3


# ---------------------------
# Tuned defaults (safe)
# ---------------------------
DRONE_EXISTS_MIN = 0.10   # if drone conf >= this, do NOT add synthetic
PART_CONF_MIN    = 0.00   # keep parts even if low conf (you can adjust inside code)
MIN_MOTORS       = 2
MIN_PARTS_TOTAL  = 3      # body + (>=2 motors) is typical
SYNTH_CONF       = 1.0    # confidence to assign to synthetic drone box

# Geometry
BODY_SEARCH_SCALE     = 1.3
FALLBACK_SEARCH_SCALE = 2.0
PAD                   = 0.20
MAX_SYNTH_PER_IMAGE   = 3
SYNTH_NMS_IOU         = 0.5


# ---------------------------
# Geometry helpers
# ---------------------------
def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v

def aabb_from_poly(poly: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))

def poly_from_aabb(x1: float, y1: float, x2: float, y2: float) -> List[Tuple[float, float]]:
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

def center_from_aabb(aabb: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = aabb
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def width_height(aabb: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = aabb
    return (max(0.0, x2 - x1), max(0.0, y2 - y1))

def expand_aabb(aabb: Tuple[float, float, float, float], scale: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = aabb
    cx, cy = center_from_aabb(aabb)
    w, h = width_height(aabb)
    ew = w * scale
    eh = h * scale
    nx1 = cx - ew / 2.0
    nx2 = cx + ew / 2.0
    ny1 = cy - eh / 2.0
    ny2 = cy + eh / 2.0
    return (clamp01(nx1), clamp01(ny1), clamp01(nx2), clamp01(ny2))

def pad_aabb(aabb: Tuple[float, float, float, float], pad: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = aabb
    w, h = width_height(aabb)
    px = pad * w
    py = pad * h
    return (clamp01(x1 - px), clamp01(y1 - py), clamp01(x2 + px), clamp01(y2 + py))

def aabb_union(aabbs: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    x1 = min(b[0] for b in aabbs)
    y1 = min(b[1] for b in aabbs)
    x2 = max(b[2] for b in aabbs)
    y2 = max(b[3] for b in aabbs)
    return (clamp01(x1), clamp01(y1), clamp01(x2), clamp01(y2))

def iou_aabb(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------
# Detection
# ---------------------------
@dataclass
class Det:
    cls: int
    conf: float
    poly: List[Tuple[float, float]]  # 4 points

    def aabb(self) -> Tuple[float, float, float, float]:
        return aabb_from_poly(self.poly)

    def center(self) -> Tuple[float, float]:
        return center_from_aabb(self.aabb())

    def wh(self) -> Tuple[float, float]:
        return width_height(self.aabb())


# ---------------------------
# IO (read/write labels)
# ---------------------------
def read_txt(path: Path, default_conf: float = 1.0) -> List[Det]:
    dets: List[Det] = []
    if not path.exists():
        return dets
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        nums = [float(x) for x in parts[1:]]

        conf = default_conf
        # remove trailing conf if present
        if len(nums) in (5, 9):  # cxcywh+conf or poly+conf
            conf = float(nums[-1])
            nums = nums[:-1]

        # axis-aligned
        if len(nums) == 4:
            cx, cy, w, h = nums
            x1 = clamp01(cx - w / 2.0)
            y1 = clamp01(cy - h / 2.0)
            x2 = clamp01(cx + w / 2.0)
            y2 = clamp01(cy + h / 2.0)
            poly = poly_from_aabb(x1, y1, x2, y2)
            dets.append(Det(cls=cls, conf=conf, poly=poly))
        else:
            if len(nums) < 8:
                continue
            pts = [(clamp01(nums[i]), clamp01(nums[i+1])) for i in range(0, 8, 2)]
            dets.append(Det(cls=cls, conf=conf, poly=pts))
    return dets

def write_txt(path: Path, dets: List[Det], decimals: int = 6) -> None:
    """
    Writes detections to a YOLO-style label file in polygon format:
      cls x1 y1 x2 y2 x3 y3 x4 y4 conf

    This writes BOTH:
      - original detections (copied from input)
      - newly created synthetic drone boxes
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = f"{{:.{decimals}f}}"
    with path.open("w") as f:
        for d in dets:
            flat = [d.cls] + [v for (x, y) in d.poly for v in (x, y)] + [d.conf]
            out = [str(int(flat[0]))] + [fmt.format(v) for v in flat[1:]]
            f.write(" ".join(out) + "\n")


# ---------------------------
# Patch logic
# ---------------------------
def nearby_in_expanded(anchor: Det, parts: List[Det], scale: float) -> List[Det]:
    sx1, sy1, sx2, sy2 = expand_aabb(anchor.aabb(), scale)
    picked: List[Det] = []
    for p in parts:
        cx, cy = p.center()
        if sx1 <= cx <= sx2 and sy1 <= cy <= sy2:
            picked.append(p)
    return picked

def connected_components(parts: List[Det], scale: float) -> List[List[int]]:
    n = len(parts)
    if n == 0:
        return []
    centers = [p.center() for p in parts]
    sizes = [max(p.wh()) for p in parts]
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            dist = math.sqrt(dx*dx + dy*dy)
            thr = scale * max(sizes[i], sizes[j])
            if dist <= thr:
                adj[i].append(j)
                adj[j].append(i)
    seen = [False]*n
    comps: List[List[int]] = []
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    return comps

def nms(dets: List[Det], iou_th: float) -> List[Det]:
    dets_sorted = sorted(dets, key=lambda d: d.conf, reverse=True)
    kept: List[Det] = []
    for d in dets_sorted:
        ok = True
        for k in kept:
            if iou_aabb(d.aabb(), k.aabb()) >= iou_th:
                ok = False
                break
        if ok:
            kept.append(d)
    return kept

def create_synth_drones(dets: List[Det]) -> Tuple[List[Det], str, Optional[Tuple[float,float,float,float]]]:
    """
    Returns (synthetic_drones, stage, aabb)
    stage:
      - "none"   : no synthetic created
      - "stage1" : created using BODY anchor
      - "stage2" : created using motor/landing clustering
    """
    drones   = [d for d in dets if d.cls == DRONE_ID]
    bodies   = [d for d in dets if d.cls == BODY_ID and d.conf >= PART_CONF_MIN]
    motors   = [d for d in dets if d.cls == MOTOR_ID and d.conf >= PART_CONF_MIN]
    landings = [d for d in dets if d.cls == LANDING_ID and d.conf >= PART_CONF_MIN]

    # If drone already exists confidently, do nothing
    if any(d.conf >= DRONE_EXISTS_MIN for d in drones):
        return ([], "none", None)

    synth: List[Det] = []

    # Stage 1: BODY present
    for body in bodies:
        near_m = sorted(nearby_in_expanded(body, motors, BODY_SEARCH_SCALE), key=lambda x: x.conf, reverse=True)
        near_l = sorted(nearby_in_expanded(body, landings, BODY_SEARCH_SCALE), key=lambda x: x.conf, reverse=True)

        use: List[Det] = []
        if len(near_m) >= MIN_MOTORS:
            use = [body] + near_m[:max(MIN_MOTORS, min(4, len(near_m)))]
            if near_l:
                use.append(near_l[0])
        else:
            cand = sorted(near_m + near_l, key=lambda x: x.conf, reverse=True)
            if len(cand) >= 2:
                use = [body] + cand[:2]

        if not use:
            continue
        if len(use) < MIN_PARTS_TOTAL:
            continue

        box = pad_aabb(aabb_union([p.aabb() for p in use]), PAD)
        synth.append(Det(cls=DRONE_ID, conf=SYNTH_CONF, poly=poly_from_aabb(*box)))

    if synth:
        synth = nms(synth, SYNTH_NMS_IOU)[:MAX_SYNTH_PER_IMAGE]
        return (synth, "stage1", synth[0].aabb())

    # Stage 2: no BODY => cluster motors+landings
    pool = motors + landings
    comps = connected_components(pool, FALLBACK_SEARCH_SCALE)
    for comp in comps:
        if len(comp) < 2:
            continue
        cluster = [pool[i] for i in comp]
        box = pad_aabb(aabb_union([p.aabb() for p in cluster]), PAD)
        synth.append(Det(cls=DRONE_ID, conf=SYNTH_CONF, poly=poly_from_aabb(*box)))

    if synth:
        synth = nms(synth, SYNTH_NMS_IOU)[:MAX_SYNTH_PER_IMAGE]
        return (synth, "stage2", synth[0].aabb())

    return ([], "none", None)


def patch_dir(in_dir: Path, out_dir: Path) -> None:
    in_dir = Path(in_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    # out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "patch_audit.csv"

    rows: List[List[str]] = []
    rows.append(["file", "created", "stage", "n_drone", "n_body", "n_motor", "n_landing", "box_x1", "box_y1", "box_x2", "box_y2"])

    files = sorted([p for p in in_dir.glob("*.txt") if p.is_file()])
    for p in files:
        dets = read_txt(p)
        n_drone   = sum(1 for d in dets if d.cls == DRONE_ID)
        n_body    = sum(1 for d in dets if d.cls == BODY_ID)
        n_motor   = sum(1 for d in dets if d.cls == MOTOR_ID)
        n_landing = sum(1 for d in dets if d.cls == LANDING_ID)

        synth, stage, box = create_synth_drones(dets)
        created = 1 if synth else 0

        out_dets = dets + synth
        write_txt(out_dir / p.name, out_dets)

        if box is None:
            rows.append([p.name, str(created), stage, str(n_drone), str(n_body), str(n_motor), str(n_landing), "", "", "", ""])
        else:
            x1,y1,x2,y2 = box
            rows.append([p.name, str(created), stage, str(n_drone), str(n_body), str(n_motor), str(n_landing),
                         f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}"])

    with audit_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Patch label directory by adding synthetic drone boxes (2 args only).")
    ap.add_argument("input_dir", help="Directory containing *.txt YOLO label files")
    ap.add_argument("output_dir", help="Directory to write patched *.txt label files")
    args = ap.parse_args()

    in_dir = Path(args.input_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if not in_dir.exists() or not in_dir.is_dir():
        raise SystemExit(f"Input directory not found: {in_dir}")

    patch_dir(in_dir, out_dir)
    print(f"✅ Done. Patched labels in: {out_dir}")
    print(f"🧾 Audit CSV: {out_dir / 'patch_audit.csv'}")


if __name__ == "__main__":
    main()
