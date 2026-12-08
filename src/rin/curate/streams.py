"""Which frames belong to one stream: one camera, in one split, and by default on one day.

Shared by every curation step that treats a camera's footage as a whole (centre, dedupe, select),
so they can't disagree. A stream never mixes splits (a camera's val clips mustn't continue its
pool stream, D-13). Centre and dedupe also split by day (yesterday's last frame isn't "the frame
before" today's first); select doesn't: its turns are per camera (D-38), or a pool spanning many
days of one camera would give every day an equal share, quiet days and busy ones alike (audit
2026-12-07 §2.3).
"""

from __future__ import annotations


def stream_sql(media: str = "d", *, day: bool = True) -> str:
    """A SQL expression naming the stream of a row of the `media` table aliased `media`.

    With a camera: 'camera <camera> (<site>, <split>, <day>)', where site and day read 'no site'
    and 'no day' when the media doesn't know them; without the day when `day` is False. Without a
    camera: 'media <media_id>', so each such file is its own stream.
    """
    d = media
    day_sql = f" || ', ' || coalesce(strftime(CAST({d}.started_at AS DATE), '%Y-%m-%d'), 'no day')" if day else ""
    return (
        f"CASE WHEN {d}.camera IS NULL THEN 'media ' || {d}.media_id "
        f"ELSE 'camera ' || {d}.camera || ' (' || coalesce({d}.site, 'no site') || ', ' || {d}.split"
        f"{day_sql} || ')' END"
    )
