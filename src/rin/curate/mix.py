"""curate.mix: ranked frame sets merged so every budget holds them in fixed shares."""

from __future__ import annotations

import pyarrow as pa

from rin.master import Master
from rin.run import Run


def mix(m: Master, ranked: list[Run], *, shares: list[float]) -> Run:
    """One ranking from several ranked frame sets, so that the first N frames hold about
    `shares` of each, for every N. E.g. frames with the concept and frames without it at
    [0.8, 0.2]: positions 1-5 are four from the first and one from the second.

    Each next frame comes from the set furthest behind its share (ties: the earlier set), taken
    in that set's own rank order. The result stops when a set runs out, so no tail is lopsided.
    The sets must be ranked, hold pool frames only (it feeds training), hold at least one frame
    each and share no frame; shares are positive and sum to 1.
    """
    if not isinstance(ranked, list) or len(ranked) < 2:
        raise ValueError(f"ranked must be a list of at least two frame sets, got {ranked!r}")
    if not isinstance(shares, list) or len(shares) != len(ranked) or any(
            isinstance(s, bool) or not isinstance(s, (int, float)) or s <= 0 for s in shares):
        raise ValueError(f"shares must be one positive number per frame set, got {shares!r}")
    if abs(sum(shares) - 1) > 1e-9:
        raise ValueError(f"shares must sum to 1, got {shares!r} (sum {sum(shares)})")
    lists = []
    for run in ranked:
        if not isinstance(run, Run) or "frame_sets" not in run.tables:
            raise TypeError(f"mix takes ranked frame sets; got {run!r}")
        rows = m.sql("SELECT media_id, frame_idx, rank FROM frame_sets WHERE run_id = ? ORDER BY rank",
                     [run.id]).fetchall()
        if not rows:
            raise ValueError(f"{run.id} holds no frame; its share would silently be zero")
        if any(r[2] is None for r in rows):
            raise ValueError(f"{run.id} has frames without a rank; mix needs ranked frame sets")
        not_pool = m.sql("""SELECT DISTINCT d.split FROM frame_sets s JOIN media d USING (media_id)
                            WHERE s.run_id = ? AND d.split <> 'pool' ORDER BY 1""", [run.id]).fetchall()
        if not_pool:
            raise ValueError(f"{run.id} holds {[r[0] for r in not_pool]} frames; mix takes only pool frames")
        lists.append([(r[0], r[1]) for r in rows])
    seen: set = set()
    for run, frames in zip(ranked, lists):
        if seen & set(frames):
            raise ValueError(f"{run.id} shares frames with an earlier set; a frame would enter the mix twice")
        seen |= set(frames)

    order, taken = [], [0] * len(lists)
    while True:
        k = len(order) + 1
        i = max(range(len(lists)), key=lambda j: (shares[j] * k - taken[j], -j))
        if taken[i] == len(lists[i]):
            break
        order.append(lists[i][taken[i]])
        taken[i] += 1
    with m.writer(step="curate.mix", config={"shares": shares}, inputs=[r.id for r in ranked]) as w:
        w.write("frame_sets", pa.table({
            "media_id": [f[0] for f in order],
            "frame_idx": pa.array([f[1] for f in order], pa.int64()),
            "rank": pa.array(range(len(order)), pa.int64()),
        }))
    return m.run(w.run_id)
