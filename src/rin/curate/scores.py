"""curate.score_frames and curate.keep: measure cheap numbers about each frame once, then
choose frames with thresholds over the stored numbers (D-26).
"""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
from jaxtyping import Float

from rin.master import Master
from rin.media import TICK_TOLERANCE, Rgb, frame_on_screen, read_frames
from rin.run import Run

SCORE_WIDTH = 320
"""Frames are scored on a copy this wide (height keeps the aspect ratio): 1920×1080 -> 320×180.
The scores only need coarse structure, and the small copy keeps scoring cheap."""

DARK_BELOW = 16 / 255
BRIGHT_ABOVE = 239 / 255
BLOCK = 16
"""motion_block's block side, in pixels of the scoring copy: about a distant person's height."""

MOTION = {"motion", "motion_block"}
SCORES = {
    "motion": "Mean absolute brightness change (0-1) from the frame on screen `motion_gap` seconds "
              "earlier (decoded if it isn't in the set), so the score is the same at every sampling "
              "rate. A frame less than the gap from the start is compared with the frame the gap "
              "after it. Not set when there is no other frame to compare with (an image)",
    "motion_block": "The largest mean change in any BLOCK x BLOCK block, after taking the frame's "
                    "median signed change away from every pixel: a small mover barely moves the whole-frame "
                    "mean, and a camera's gain or exposure shift moves every pixel at once (audit "
                    "2026-11-30 §3.4). Same comparison frame as motion",
    "blur": "Variance of the Laplacian of the brightness (0-1 scale): low means few sharp edges",
    "dark": f"Share of pixels darker than {DARK_BELOW * 255:.0f}/255",
    "bright": f"Share of pixels brighter than {BRIGHT_ABOVE * 255:.0f}/255",
}
"""What each score means. The names are what `keep`'s `where` text refers to."""

Gray = Float[np.ndarray, "height width"]


def _gray(rgb: Rgb) -> Gray:
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0


def _blur(gray: Gray) -> float:
    lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(lap.var())


def _motion_block(a: Gray, b: Gray) -> float:
    # The median of the signed change, then the size: a gain shift moves every pixel the same way, and a
    # dark mover under a brightening still stands out (the size first would cancel it; audit 2026-12-07 §1.5).
    diff = b - a
    change = np.abs(diff - np.median(diff))
    height, width = change.shape
    h, w = (height // BLOCK) * BLOCK, (width // BLOCK) * BLOCK
    if not h or not w:
        raise ValueError(f"a {change.shape} scoring copy is smaller than one {BLOCK} px block")

    def peak(c: Gray) -> float:
        return float(c.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3)).max())

    # Two grids, from the top-left and the bottom-right corner, so whole blocks cover every pixel
    # (320x180 leaves 4 rows over).
    return max(peak(change[:h, :w]), peak(change[height - h:, width - w:]))


def _compared_with(pts: np.ndarray, idx: list[int], gap: float) -> list[int | None]:
    """For each sampled frame, the frame on screen `gap` seconds before it, or after it near the
    start; None when that is the frame itself (no other frame within reach)."""
    own = pts[idx]
    early = own - gap < -TICK_TOLERANCE
    other = np.where(early, frame_on_screen(pts, own + gap), frame_on_screen(pts, np.maximum(own - gap, 0.0)))
    return [None if o == i else int(o) for i, o in zip(idx, other, strict=True)]


def score_frames(m: Master, frames: Run, names: list[str], *, motion_gap: float | None = None) -> Run:
    """Measure each frame of a frame set. Decodes video (CPU); the numbers are stored so that
    choosing thresholds later (`keep`) never decodes again. Names: see SCORES.

    motion_gap: seconds between a frame and the frame it is compared with, for the motion scores
                (required when one is asked for). Fixed in time, so a threshold means the same at
                every sampling rate. Not divided by time: once a small mover has passed its own
                width, the change no longer grows with the gap."""
    unknown = [n for n in names if n not in SCORES]
    if not names or unknown or len(set(names)) != len(names):
        raise ValueError(f"names must be distinct, from {sorted(SCORES)}; got {names!r}")
    wants_motion = bool(MOTION & set(names))
    if wants_motion and (isinstance(motion_gap, bool) or not isinstance(motion_gap, (int, float))
                         or not motion_gap > 0):
        raise ValueError(f"motion scores need motion_gap, a positive number of seconds; got {motion_gap!r}")
    if not wants_motion and motion_gap is not None:
        raise ValueError(f"motion_gap is only for {sorted(MOTION)}, which names doesn't ask for: {names}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"score_frames needs a frame set; {frames.id} wrote {frames.tables}")

    config = {"names": names, "width": SCORE_WIDTH, "dark_below": DARK_BELOW, "bright_above": BRIGHT_ABOVE}
    if wants_motion:
        config |= {"motion_gap": motion_gap, "block": BLOCK, "block_median": "signed"}  # "abs" before 2026-12-08
    with m.writer(step="curate.score_frames", config=config, inputs=[frames.id]) as w:
        per_media = m.sql(
            """SELECT d.media_id, d.path, d.width, d.height, list(s.frame_idx ORDER BY s.frame_idx),
                      (SELECT list(f.pts ORDER BY f.frame_idx) FROM frames f WHERE f.media_id = d.media_id)
               FROM frame_sets s JOIN media d USING (media_id)
               WHERE s.run_id = ? GROUP BY ALL ORDER BY d.path""",
            [frames.id],
        ).fetchall()

        cols: dict[str, list] = {"media_id": [], "frame_idx": [], "name": [], "value": []}

        def add(media_id: str, idx: list[int], name: str, values: list[float]) -> None:
            cols["media_id"] += [media_id] * len(idx)
            cols["frame_idx"] += idx
            cols["name"] += [name] * len(idx)
            cols["value"] += values

        for n, (media_id, path, width, height, idx, pts) in enumerate(per_media, start=1):
            started = time.perf_counter()
            size = (SCORE_WIDTH, max(2, round(SCORE_WIDTH * height / width / 2) * 2))
            other = _compared_with(np.asarray(pts, np.float64), idx, motion_gap) if wants_motion else []
            decode = sorted(set(idx) | {o for o in other if o is not None})
            gray_of = {i: _gray(rgb) for i, rgb in read_frames(m.layout.media_file(path), decode, size=size)}
            grays = [gray_of[i] for i in idx]
            pairs = ([(i, gray_of[o], gray_of[i]) for i, o in zip(idx, other, strict=True) if o is not None]
                     if wants_motion else [])
            if "motion" in names and pairs:
                add(media_id, [i for i, _, _ in pairs], "motion", [float(np.abs(b - a).mean()) for _, a, b in pairs])
            if "motion_block" in names and pairs:
                add(media_id, [i for i, _, _ in pairs], "motion_block", [_motion_block(a, b) for _, a, b in pairs])
            if "blur" in names:
                add(media_id, idx, "blur", [_blur(g) for g in grays])
            if "dark" in names:
                add(media_id, idx, "dark", [float((g < DARK_BELOW).mean()) for g in grays])
            if "bright" in names:
                add(media_id, idx, "bright", [float((g > BRIGHT_ABOVE).mean()) for g in grays])
            print(f"[{n}/{len(per_media)}] {path}: {len(idx)} frames ({len(decode)} decoded), "
                  f"{time.perf_counter() - started:.1f} s")

        w.write("frame_scores", pa.table(cols))
    return m.run(w.run_id)


def keep(m: Master, scores: Run, *, where: str) -> Run:
    """The frames of a scoring run whose scores pass `where`, an SQL condition over the score
    names, e.g. "motion >= 0.01 AND blur >= 0.002". Saved in the run's config, so the
    threshold is never lost. A frame missing a score named in `where` (an image has no motion)
    does not pass. Choosing new thresholds is a new keep run; nothing is decoded again.
    """
    if not isinstance(where, str) or not where.strip():
        raise ValueError(f"where must be an SQL condition, got {where!r}")
    if "frame_scores" not in scores.tables:
        raise TypeError(f"keep needs a score_frames run; {scores.id} wrote {scores.tables}")
    names = [n for (n,) in m.sql(
        "SELECT DISTINCT name FROM frame_scores WHERE run_id = ? ORDER BY name", [scores.id]
    ).fetchall()]
    if any(n not in SCORES for n in names):  # names become column names below
        raise ValueError(f"{scores.id} holds scores Rin doesn't know: {names}")
    columns = ", ".join(f"max(value) FILTER (WHERE name = '{n}') AS {n}" for n in names)
    passed = m.sql(
        f"""SELECT media_id, frame_idx FROM (
                SELECT media_id, frame_idx, {columns}
                FROM frame_scores WHERE run_id = ? GROUP BY media_id, frame_idx)
            WHERE {where} ORDER BY media_id, frame_idx""",
        [scores.id],
    ).fetchall()
    if not passed:
        raise ValueError(f"No frame of {scores.id} passes {where!r}")
    table = pa.table({
        "media_id": [media_id for media_id, _ in passed],
        "frame_idx": pa.array([idx for _, idx in passed], pa.int64()),
        "rank": pa.nulls(len(passed), pa.int64()),
    })
    with m.writer(step="curate.keep", config={"where": where}, inputs=[scores.id]) as w:
        w.write("frame_sets", table)
    return m.run(w.run_id)
