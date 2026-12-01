"""curate.with_labels: the frames of a frame set on which a labels run found something."""

from __future__ import annotations

import pyarrow as pa

from rin.dataset import check_labelled
from rin.master import Master
from rin.run import Run


def with_labels(m: Master, frames: Run, labels: Run | list[Run], *, where: str) -> Run:
    """A frame set holding the frames of `frames` on which `labels` has at least one box passing
    `where`, an SQL condition over the instances columns, e.g. "class = 'forklift' AND score >= 0.5",
    unranked. Kept in the run's config, so the condition is never lost.

    E.g. only the frames where the teacher saw the concept, for a selection that ranks those.
    `labels` is one labels run or several that split the frames between them, as `m.dataset`
    takes them (D-37: a rebuilt pool labels only its new frames). A frame no labels run looked at
    would be left out like a frame where nothing was found, so every frame must be covered by
    exactly one of them; otherwise it is refused.
    """
    labels = [labels] if isinstance(labels, Run) else list(labels)
    if not isinstance(frames, Run) or "frame_sets" not in frames.tables:
        raise TypeError(f"with_labels needs a frame set; {frames!r} has no frame_sets")
    for run in labels:
        if not isinstance(run, Run) or "instances" not in run.tables:
            raise TypeError(f"with_labels needs labels runs; {run!r} has no instances")
    if not labels:
        raise ValueError("labels is empty")
    if len({r.id for r in labels}) != len(labels):
        raise ValueError("labels lists a run twice")
    if not isinstance(where, str) or not where.strip():
        raise ValueError(f"where must be an SQL condition, got {where!r}")
    keys = m.sql("SELECT DISTINCT media_id, frame_idx FROM frame_sets WHERE run_id = ?", [frames.id]).fetchall()
    check_labelled(m, labels, keys)
    ids = [r.id for r in labels]
    rows = m.sql(
        f"""SELECT media_id, frame_idx FROM frame_sets WHERE run_id = ?
            INTERSECT SELECT media_id, frame_idx FROM instances WHERE list_contains(?, run_id) AND ({where})
            ORDER BY ALL""",
        [frames.id, ids],
    ).fetchall()
    if not rows:
        raise ValueError(f"No frame of {frames.id} has a box of {ids} passing {where!r}")
    with m.writer(step="curate.with_labels", config={"where": where}, inputs=[frames.id, *ids]) as w:
        w.write("frame_sets", pa.table({
            "media_id": [media_id for media_id, _ in rows],
            "frame_idx": pa.array([idx for _, idx in rows], pa.int64()),
            "rank": pa.nulls(len(rows), pa.int64()),
        }))
    return m.run(w.run_id)
