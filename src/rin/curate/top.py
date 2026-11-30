"""curate.top: frames ranked by one stored score, highest first."""

from __future__ import annotations

import pyarrow as pa

from rin.curate.scores import SCORES
from rin.master import Master
from rin.run import Run


def top(m: Master, frames: Run, scores: Run, *, name: str, n_max: int) -> Run:
    """The `n_max` frames of frame set `frames` with the highest score `name` in `scores` (a
    score_frames run), ranked highest first, ties by (media_id, frame_idx); budget N is the
    first N. Over the whole frame set, not per camera. Every frame of `frames` must have the
    score, and only `pool` frames are ranked (as in select). Deterministic: no seed.
    """
    if name not in SCORES:
        raise ValueError(f"name must be one of {sorted(SCORES)}, got {name!r}")
    if "frame_sets" not in frames.tables:
        raise TypeError(f"top needs a frame set; {frames.id} wrote {frames.tables}")
    if "frame_scores" not in scores.tables:
        raise TypeError(f"top needs a score_frames run; {scores.id} wrote {scores.tables}")
    if not isinstance(n_max, int) or isinstance(n_max, bool) or not 0 < n_max <= len(frames):
        raise ValueError(f"n_max must be between 1 and the {len(frames)} frames of {frames.id}, got {n_max!r}")
    not_pool = m.sql(
        """SELECT DISTINCT d.split FROM frame_sets s JOIN media d USING (media_id)
           WHERE s.run_id = ? AND d.split <> 'pool' ORDER BY 1""",
        [frames.id],
    ).fetchall()
    if not_pool:
        raise ValueError(f"{frames.id} holds {[r[0] for r in not_pool]} frames; top reads only pool frames")
    rows = m.sql(
        """SELECT s.media_id, s.frame_idx, c.value FROM frame_sets s
           LEFT JOIN (SELECT * FROM frame_scores WHERE run_id = ? AND name = ?) c USING (media_id, frame_idx)
           WHERE s.run_id = ? ORDER BY c.value DESC NULLS FIRST, s.media_id, s.frame_idx""",
        [scores.id, name, frames.id],
    ).fetchall()
    missing = [(media_id, idx) for media_id, idx, value in rows if value is None]
    if missing:
        raise ValueError(f"{scores.id} has no {name!r} score for {len(missing)} frames of {frames.id}, e.g. {missing[:3]}")
    picked = rows[:n_max]
    with m.writer(step="curate.top", config={"name": name, "n_max": n_max}, inputs=[frames.id, scores.id]) as w:
        w.write("frame_sets", pa.table({
            "media_id": [r[0] for r in picked],
            "frame_idx": pa.array([r[1] for r in picked], pa.int64()),
            "rank": pa.array(range(len(picked)), pa.int64()),
        }))
    return m.run(w.run_id)
