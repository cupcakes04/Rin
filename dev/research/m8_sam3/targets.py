"""M8 step 2b: targets from JRDB's truth, the people a person would point at (CPU, core environment).

A target is one truth track in one camera:
- its **point frame** is its first box that is hand-drawn (not interpolated), fully visible, not
  truncated, at least MIN_POINT_PX tall, and at least EDGE_PX from every edge of the frame: JRDB calls
  a person cut off at a camera seam "fully visible", and nobody points at a 10 px sliver (pilot,
  61752), or at a person cut off at the top or bottom (audit 2026-12-09 §2.4);
- it is followed to its last labelled frame in that camera (`stop_frame`);
- it must be visible (fully or mostly, the frames score.py scores as visible) on at least MIN_SEEN_S
  seconds of frames after the point.
Target ids: track_id * 10 + camera, so one person in two cameras is two targets.
"""

from __future__ import annotations

from rin import Master, Run

FPS = 15.0
MIN_SEEN_S = 3.0
MIN_POINT_PX = 60.0
EDGE_PX = 2.0


def build(m: Master, truth: Run, media_ids: list[str]) -> list[dict]:
    rows = m.sql(
        """WITH occ AS (SELECT instance_idx, answer AS occlusion FROM decisions
                        WHERE run_id = $truth AND question = 'occlusion'),
                interp AS (SELECT instance_idx, answer AS interpolated FROM decisions
                           WHERE run_id = $truth AND question = 'interpolated'),
                trunc AS (SELECT instance_idx, answer AS truncated FROM decisions
                          WHERE run_id = $truth AND question = 'truncated')
           SELECT i.media_id, d.camera, d.height, d.width, i.track_id, i.frame_idx, i.x0, i.y0, i.x1, i.y1,
                  occ.occlusion, interp.interpolated, trunc.truncated
           FROM instances i JOIN media d USING (media_id)
           LEFT JOIN occ USING (instance_idx) LEFT JOIN interp USING (instance_idx) LEFT JOIN trunc USING (instance_idx)
           WHERE i.run_id = $truth AND i.track_id IS NOT NULL AND list_contains($media, i.media_id)
           ORDER BY i.media_id, i.track_id, i.frame_idx""",
        params={"truth": truth.id, "media": media_ids},
    ).fetchall()
    by_track: dict[tuple[str, int], list[tuple]] = {}
    for r in rows:
        by_track.setdefault((r[0], r[4]), []).append(r[:3] + r[4:])  # width kept apart, below
    widths = {r[0]: r[3] for r in rows}
    targets = []
    for (media_id, track), obs in sorted(by_track.items()):
        camera, height = int(obs[0][1].removeprefix("image_")), obs[0][2]
        width = widths[media_id]
        # o: media, camera, height, track, frame, x0, y0, x1, y1, occlusion, interpolated, truncated
        point = next((o for o in obs if o[9] == "fully_visible" and o[10] == "no" and o[11] == "no"
                      and (o[8] - o[6]) * height >= MIN_POINT_PX
                      and o[5] * width >= EDGE_PX and o[7] * width <= width - EDGE_PX
                      and o[6] * height >= EDGE_PX and o[8] * height <= height - EDGE_PX), None)
        if point is None:
            continue
        after = [o for o in obs if o[4] > point[4]]
        seen = sum(o[9] in ("fully_visible", "mostly_visible") for o in after)
        if seen < MIN_SEEN_S * FPS:
            continue
        targets.append({
            "target": track * 10 + camera, "class": "person", "media_id": media_id,
            "point_frame": point[4], "stop_frame": obs[-1][4], "box": [point[5], point[6], point[7], point[8]],
        })
    return targets
