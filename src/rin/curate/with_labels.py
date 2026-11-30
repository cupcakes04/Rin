"""curate.with_labels: the frames of a frame set on which a labels run found something."""

from __future__ import annotations

import pyarrow as pa

from rin.master import Master
from rin.run import Run


def with_labels(m: Master, frames: Run, labels: Run, *, where: str) -> Run:
    """A frame set holding the frames of `frames` on which `labels` has at least one box passing
    `where`, an SQL condition over the instances columns, e.g. "class = 'forklift' AND score >= 0.5",
    unranked. Kept in the run's config, so the condition is never lost.

    E.g. only the frames where the teacher saw the concept, for a selection that ranks those.
    A frame `labels` never looked at is left out like a frame where it found nothing, so the
    labels run must cover `frames`; a frame it doesn't cover is refused.
    """
    for run, table in ((frames, "frame_sets"), (labels, "instances")):
        if not isinstance(run, Run) or table not in run.tables:
            raise TypeError(f"with_labels needs a frame set and a labels run; {run!r} has no {table}")
    if not isinstance(where, str) or not where.strip():
        raise ValueError(f"where must be an SQL condition, got {where!r}")
    # what the labels run looked at, as m.dataset reads it: its own frame set (a person's work),
    # else the frame sets it was given (a teacher)
    covered = [labels.id] if "frame_sets" in labels.tables else [
        i for i in labels.inputs if "frame_sets" in m.run(i).tables]
    uncovered = m.sql(
        """SELECT count(*) FROM (SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?
           EXCEPT SELECT media_id, frame_idx FROM frame_sets WHERE list_contains(?, run_id))""",
        [frames.id, covered],
    ).fetchall()[0][0]
    if uncovered:
        raise ValueError(f"{labels.id} didn't label {uncovered} frames of {frames.id}")
    rows = m.sql(
        f"""SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?
            INTERSECT SELECT media_id, frame_idx FROM instances WHERE run_id = ? AND ({where})
            ORDER BY ALL""",
        [frames.id, labels.id],
    ).fetchall()
    if not rows:
        raise ValueError(f"No frame of {frames.id} has a box of {labels.id} passing {where!r}")
    with m.writer(step="curate.with_labels", config={"where": where}, inputs=[frames.id, labels.id]) as w:
        w.write("frame_sets", pa.table({
            "media_id": [media_id for media_id, _ in rows],
            "frame_idx": pa.array([idx for _, idx in rows], pa.int64()),
            "rank": pa.nulls(len(rows), pa.int64()),
        }))
    return m.run(w.run_id)
