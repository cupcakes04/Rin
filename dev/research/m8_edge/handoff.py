"""M8 step 3c: the hand-off and re-anchoring, on stored runs (CPU, core environment).

    uv run python dev/research/m8_edge/handoff.py EDGE_RUN SAM3_RUN [never] [--follow position]
    uv run python dev/research/m8_edge/handoff.py EDGE_RUN SAM3_RUN [never] --follow appearance EMBED_RUN TAU

EDGE_RUN is a boxmot.track run on the frames SAM3 was fed from; SAM3_RUN a sam3.stream run, whose
targets are followed. Per target:
- **the hand-off:** on the point frame, the edge track whose box best overlaps the pointed box
  (IoU >= MIN_IOU) becomes the target's id. With none (most often the person is detected but the
  tracker hasn't confirmed their track yet: a track gets its id on its second hit), each following
  frame up to HANDOFF_WAIT_S tries the pointed box again, as a live system would wait for the
  track; the frames before the hand-off have no box (lost);
- **every frame after it**, up to the stop: the box of the id's track on that frame, or none;
- **re-anchoring** (unless `never`): on each frame SAM3 looked at (every SAM3_RUN's n-th frame from
  the point), the edge track best matching SAM3's box (IoU >= MIN_IOU) takes the id, if it isn't
  the id already; when SAM3 has no box, or no edge track matches it, the id stays;
- **following** (`--follow position`, borrowed from SAM3, which never lets go of its target): when
  the id's track has no box, for up to FOLLOW_WAIT_S after its last box, the id moves to a track
  first seen after that box (a new track, not a bystander already tracked) whose box centre is
  within FOLLOW_GATE of the last box's height from its centre and whose height is within
  FOLLOW_SIZE times it; the nearest wins. If the id's own track comes back first, it stays;
- **following by appearance** (`--follow appearance EMBED_RUN TAU`; EMBED_RUN a boxmot.embed_boxes
  run of EDGE_RUN's tracked boxes): the reference is the ReID vector of the edge box the target
  was handed to, kept for good (as SAM3 keeps the pointed frame). On a frame SAM3 didn't look at,
  if the id's box is less similar to it than TAU (cosine), the id lets go of that track (the veto;
  a track that slid onto a bystander). While the id has no box, for up to FOLLOW_WAIT_S after its
  last box, it moves to the track most similar to the reference (at least TAU), whose centre is
  within APPEARANCE_GATE of the last box's height from it, other than a track it let go.
Writes a research.m8_handoff run holding one box per target per frame (track_id = the target, as
sam3.stream does; config every_nth 1), so score.py and compare.py score it as they score SAM3.
An existing run with the same inputs and config is reused. Prints RESULT with the run id.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

from rin import Master, Run

ROOT = Path(__file__).resolve().parents[3]
MIN_IOU = 0.3
HANDOFF_WAIT_S = 1.0
FPS = 15
FOLLOW_WAIT_S = 1.0
FOLLOW_GATE = 0.5
FOLLOW_SIZE = 1.5
APPEARANCE_GATE = 1.0
FOLLOWS = ("none", "position", "appearance")


def successor(last: np.ndarray, lost_at: int, here: dict[int, np.ndarray], born: dict[int, int]) -> int | None:
    """The new track nearest the id's last box, inside the gate (see the module docstring)."""
    cx, cy, h = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2, last[3] - last[1]
    best, best_d = None, None
    for track, b in here.items():
        if born[track] <= lost_at:
            continue
        d = np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy)
        ratio = (b[3] - b[1]) / h
        if d <= FOLLOW_GATE * h and 1 / FOLLOW_SIZE <= ratio <= FOLLOW_SIZE and (best_d is None or d < best_d):
            best, best_d = track, d
    return best


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box a (4,) with boxes b (n, 4)."""
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / union


def best_track(box: np.ndarray, tracks: dict[int, np.ndarray]) -> int | None:
    """The track whose box overlaps `box` most, if at least MIN_IOU."""
    if not tracks:
        return None
    ids = list(tracks)
    ious = iou(box, np.stack([tracks[t] for t in ids]))
    k = int(ious.argmax())
    return ids[k] if ious[k] >= MIN_IOU else None


def look_alike(ref: np.ndarray, last: np.ndarray, here: dict[int, np.ndarray], vecs: dict[int, np.ndarray],
               tau: float, let_go: set[int]) -> int | None:
    """The track most like the reference (cosine >= tau) near the id's last box, not one let go."""
    cx, cy, h = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2, last[3] - last[1]
    best, best_sim = None, tau
    for track, b in here.items():
        if track in let_go:
            continue
        if np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) > APPEARANCE_GATE * h:
            continue
        sim = float(vecs[track] @ ref)
        if sim >= best_sim:
            best, best_sim = track, sim
    return best


def handoff(m: Master, edge: Run, sam3: Run, *, anchor: bool, follow: str = "none", embed: Run | None = None,
            tau: float | None = None) -> Run:
    if edge.step != "boxmot.track" or sam3.step != "sam3.stream":
        raise TypeError(f"need a boxmot.track run and a sam3.stream run, got {edge.step} and {sam3.step}")
    frame_set = sam3.inputs[0]
    if frame_set not in edge.inputs:
        raise ValueError(f"{edge.id} doesn't track the frames {sam3.id} was fed from ({frame_set})")
    targets = sam3.config["targets"]
    n = sam3.config["every_nth"] if anchor else None
    if follow not in FOLLOWS:
        raise ValueError(f"follow must be one of {FOLLOWS}, got {follow!r}")
    config = {"every_nth": 1, "targets": targets, "anchor_every": n, "min_iou": MIN_IOU, "handoff_wait_s": HANDOFF_WAIT_S}
    if (follow == "appearance") != (embed is not None and tau is not None):
        raise ValueError("following by appearance needs an embed run and tau, and only it takes them")
    if embed is not None and (embed.step != "boxmot.embed_boxes" or edge.id not in embed.inputs):
        raise ValueError(f"{embed.id} is not a boxmot.embed_boxes run of {edge.id}")
    if follow == "position":  # left out when off, so the runs made before following still match
        config["follow"] = {"by": follow, "wait_s": FOLLOW_WAIT_S, "gate": FOLLOW_GATE, "size": FOLLOW_SIZE}
    if follow == "appearance":
        config["follow"] = {"by": follow, "wait_s": FOLLOW_WAIT_S, "gate": APPEARANCE_GATE, "tau": tau}
    inputs = [edge.id, sam3.id] + ([embed.id] if embed is not None else [])
    for run_id, cfg in m.sql("SELECT run_id, config FROM runs WHERE step = 'research.m8_handoff' AND inputs = ?",
                             [inputs]).fetchall():
        if json.loads(cfg) == config:
            return m.run(run_id)

    wanted = sorted({t["media_id"] for t in targets})
    edge_boxes: dict[tuple[str, int], dict[int, np.ndarray]] = defaultdict(dict)
    for mid, fi, track, *box in m.sql(
        """SELECT media_id, frame_idx, track_id, x0, y0, x1, y1 FROM instances
           WHERE run_id = ? AND track_id IS NOT NULL AND list_contains(?, media_id)""", [edge.id, wanted]).fetchall():
        edge_boxes[(mid, fi)][track] = np.array(box)
    vec: dict[tuple[str, int, int], np.ndarray] = {}
    if embed is not None:
        vectors = embed.vectors()
        for mid, fi, track, row in m.sql(
            """SELECT i.media_id, i.frame_idx, i.track_id, e.row FROM instances i JOIN embeddings e
                 ON e.run_id = ? AND e.instance_idx = i.instance_idx
               WHERE i.run_id = ? AND i.track_id IS NOT NULL AND list_contains(?, i.media_id)""",
                [embed.id, edge.id, wanted]).fetchall():
            vec[(mid, fi, track)] = np.asarray(vectors[row], dtype=np.float32)
    born: dict[str, dict[int, int]] = defaultdict(dict)  # per media: each track's first frame
    for (mid, fi), here in sorted(edge_boxes.items()):
        for track in here:
            born[mid].setdefault(track, fi)
    looks = {(mid, fi, t): np.array(box) for mid, fi, t, *box in m.sql(
        "SELECT media_id, frame_idx, track_id, x0, y0, x1, y1 FROM instances WHERE run_id = ?", [sam3.id]).fetchall()}

    rows: dict[str, list] = defaultdict(list)
    moves = handed = late = follows = vetoes = 0
    for t in targets:
        mid, p, pointed = t["media_id"], t["point_frame"], np.array(t["box"])
        current = best_track(pointed, edge_boxes[(mid, p)])
        handed += current is not None
        last, lost_at = (edge_boxes[(mid, p)][current], p) if current is not None else (None, None)
        ref = vec[(mid, p, current)] if (embed is not None and current is not None) else None
        let_go: set[int] = set()
        for fi in range(p + 1, t["stop_frame"] + 1):
            here = edge_boxes[(mid, fi)]
            if current is None and last is None and fi - p <= HANDOFF_WAIT_S * FPS:
                current = best_track(pointed, here)
                late += current is not None
                if embed is not None and current is not None:
                    ref = vec[(mid, fi, current)]
            if (follow == "position" and current is not None and current not in here and last is not None
                    and fi - lost_at <= FOLLOW_WAIT_S * FPS):
                found = successor(last, lost_at, here, born[mid])
                if found is not None:
                    current, follows = found, follows + 1
            if (follow == "appearance" and (current is None or current not in here) and last is not None
                    and fi - lost_at <= FOLLOW_WAIT_S * FPS):
                found = look_alike(ref, last, here, {k: vec[(mid, fi, k)] for k in here}, tau, let_go)
                if found is not None:
                    current, follows = found, follows + 1
            looked = False
            if anchor and (fi - p) % n == 0 and (mid, fi, t["target"]) in looks:
                found = best_track(looks[(mid, fi, t["target"])], here)
                if found is not None and found != current:
                    current, moves = found, moves + 1
                looked = found is not None
                if looked and embed is not None and ref is None:  # never handed off: SAM3's look is the target
                    ref = vec[(mid, fi, current)]
            if (follow == "appearance" and not looked and current is not None and current in here
                    and float(vec[(mid, fi, current)] @ ref) < tau):
                let_go.add(current)
                current, vetoes = None, vetoes + 1
            if current is not None and current in here:
                last, lost_at = here[current], fi
                let_go.clear()
                x0, y0, x1, y1 = here[current]
                for k, v in (("media_id", mid), ("frame_idx", fi), ("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1),
                             ("track_id", t["target"])):
                    rows[k].append(v)
    k = len(rows["media_id"])
    with m.writer(step="research.m8_handoff", config=config, inputs=inputs) as w:
        w.write("instances", pa.table({
            "instance_idx": list(range(k)), "media_id": rows["media_id"], "frame_idx": rows["frame_idx"],
            "class": ["person"] * k, "score": pa.nulls(k, pa.float64()),
            "x0": rows["x0"], "y0": rows["y0"], "x1": rows["x1"], "y1": rows["y1"],
            "mask_rle": pa.nulls(k, pa.string()), "keypoints": pa.nulls(k), "track_id": rows["track_id"],
        }))
        print(f"m8_handoff: {handed} of {len(targets)} targets handed on the point frame, {late} later (within "
              f"{HANDOFF_WAIT_S} s), {moves} re-anchor moves, {follows} follows, {vetoes} vetoes, "
              f"{k} boxes", flush=True)
    return m.run(w.run_id)


def main() -> None:
    args = sys.argv[1:]
    follow, embed, tau = "none", None, None
    if "--follow" in args:
        k = args.index("--follow")
        follow = args[k + 1]
        if follow == "appearance":
            embed, tau = args[k + 2], float(args[k + 3])
            args = args[:k] + args[k + 4:]
        else:
            args = args[:k] + args[k + 2:]
    if len(args) not in (2, 3) or (len(args) == 3 and args[2] != "never"):
        raise SystemExit(__doc__)
    m = Master(ROOT / "workspace" / "store")
    run = handoff(m, m.run(args[0]), m.run(args[1]), anchor=len(args) == 2, follow=follow,
                  embed=m.run(embed) if embed else None, tau=tau)
    print(f"RESULT {args[0]} {args[1]} {'never' if len(args) == 3 else 'anchored'} follow {follow} {tau}: {run.id}",
          flush=True)


if __name__ == "__main__":
    main()
